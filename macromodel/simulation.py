"""This module implements the core simulation engine for the macroeconomic model.

The simulation handles multiple countries, their interactions through goods markets,
exchange rates, and rest-of-world effects. It provides functionality to:
- Initialize a simulation from preprocessed economic data
- Run time-stepped iterations of the economic model
- Reset the simulation state
- Save and load simulation states
- Track various economic metrics across countries
"""

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np
import pandas as pd
from numba import njit

from macro_data import DataWrapper
from macro_data.configuration import CountryDataConfiguration
from macromodel.agents.agent import Agent
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.country import Country
from macromodel.country.regional_aggregator import RegionalAggregator
from macromodel.exchange_rates import ExchangeRates
from macromodel.markets.goods_market import GoodsMarket
from macromodel.rest_of_the_world import RestOfTheWorld
from macromodel.timestep import Timestep
from macromodel.timeseries import TimeSeries

@dataclass
class Simulation:
    """A multi-country macroeconomic simulation engine.

    This class orchestrates the simulation of multiple interacting economies, including:
    - Multiple country-level economic models
    - Rest of world interactions
    - Global goods market clearing
    - Exchange rate dynamics

    The simulation can be stepped through time, with each iteration updating all
    economic actors and markets in sequence. Results can be saved for later analysis.

    Attributes:
        countries (dict[str, Country]): Dictionary of country models, keyed by country code
        rest_of_the_world (RestOfTheWorld): Model for rest-of-world economic interactions
        goods_market (GoodsMarket): Global goods market clearing mechanism
        exchange_rates (ExchangeRates): Exchange rate dynamics between countries
        timestep (Timestep): Current simulation timestep
        configuration (SimulationConfiguration): Simulation parameters and settings
        initial_year (int): Starting year of the simulation
        ts (Timeseries): Time series of economic variables
        aggregate_country_price_index (float): Aggregate price index across all countries
    """

    countries: dict[str, Country]
    rest_of_the_world: RestOfTheWorld
    goods_market: GoodsMarket
    exchange_rates: ExchangeRates
    timestep: Timestep
    configuration: SimulationConfiguration
    initial_year: int
    ts: TimeSeries
    aggregate_country_price_index: float = 1.0
    regional_aggregator: Optional[RegionalAggregator] = None
    prehooks: list[Callable] = field(default_factory=list)

    @classmethod
    def from_datawrapper(
        cls,
        datawrapper: DataWrapper,
        simulation_configuration: SimulationConfiguration,
    ):
        """Initialize a simulation from preprocessed economic data.

        This method creates a new simulation instance using preprocessed data from a DataWrapper
        object and a simulation configuration. It sets up all countries, markets, and economic
        relationships based on the provided data and configuration.

        Args:
            datawrapper (DataWrapper): Preprocessed economic data for all countries
            simulation_configuration (SimulationConfiguration): Configuration parameters for the simulation

        Returns:
            Simulation: A new simulation instance initialized with the provided data

        Raises:
            ValueError: If a country in the simulation configuration is not found in the data
        """

        data_configuration = datawrapper.configuration
        for country, country_sim_conf in simulation_configuration.country_configurations.items():
            if country not in data_configuration.country_configs:
                raise ValueError(
                    f"Country {country} not found in the data configuration. Please use a valid data configuration."
                )
            if not check_compatibility(data_configuration.country_configs[country], country_sim_conf):  # type: ignore
                datawrapper.synthetic_countries[country].reset_firm_function_dependent(
                    **country_sim_conf.firms.reset_params,
                    zero_initial_debt=False,
                    zero_initial_deposits=False,
                )

        countries_without_row = [c for c in datawrapper.all_country_names if c != "ROW"]
        countries_with_row = datawrapper.all_country_names

        running_multi_country = len(countries_without_row) > 1

        model_dict = {
            country_name: country.synthetic_goods_market.exchange_rates_model
            for country_name, country in datawrapper.synthetic_countries.items()
        }

        emission_factors = datawrapper.emission_factors

        emission_factors = np.array(
            [
                emission_factors["coal"],  # B05a
                emission_factors["gas"],  # B05b
                emission_factors["oil"],  # B05c
                emission_factors["coke_refining"],  # C19
            ]
        )

        exchange_rates = ExchangeRates.from_data(
            exchange_rates_data=datawrapper.exchange_rates,
            exchange_rate_config=simulation_configuration.exchange_rates_configuration,
            initial_year=datawrapper.configuration.year,
            country_names=countries_without_row,
            exchange_rates_model=model_dict,
        )

        countries = {
            country_name: Country.from_pickled_country(
                synthetic_country=datawrapper.synthetic_countries[country_name],
                country_configuration=simulation_configuration.country_configurations[country_name],
                exchange_rates=exchange_rates,
                country_name=country_name,
                all_country_names=countries_with_row,
                industries=datawrapper.industries,
                initial_year=datawrapper.configuration.year,
                t_max=simulation_configuration.t_max,
                running_multiple_countries=running_multi_country,
                emission_factors_usd=emission_factors,
            )
            for country_name in countries_without_row
        }

        row_firm_exo_prices = next(
            (
                datawrapper.synthetic_countries[c].firm_exo_prices
                for c in countries_without_row
                if datawrapper.synthetic_countries[c].firm_exo_prices is not None
            ),
            None,
        )

        rest_of_the_world = RestOfTheWorld.from_pickled_row(
            country_name="ROW",
            all_country_names=countries_with_row,
            n_industries=datawrapper.n_industries,
            synthetic_row=datawrapper.synthetic_rest_of_the_world,
            configuration=simulation_configuration.row_configuration,
            calibration_data_before=datawrapper.calibration_before,
            calibration_data_during=datawrapper.calibration_during,
            firm_exo_prices=row_firm_exo_prices,
            industries=datawrapper.industries,
        )

        goods_market_participants = {
            country_name: country.get_goods_market_participants() for country_name, country in countries.items()
        }

        goods_market_participants["ROW"] = [rest_of_the_world]

        row_index = sorted(countries_with_row).index("ROW")

        # The goods market reshapes these flat arrays into (country, country, industry) and indexes
        # them positionally in the participant order (== goods_market_participants keys ==
        # countries_with_row). The trade-proportion DataFrames are sort_index()-ed (alphabetical),
        # so taking .values directly would feed the countries in the WRONG order and permute both the
        # origin and destination axes (e.g. sourcing C24B from non-producers). Reindex explicitly to
        # the exact participant order before .values so origin/destination line up with the market's
        # country indexing. This only realigns the array; it does not change any observed trade flow.
        _tp_order = [str(c) for c in countries_with_row]
        _tp_index = pd.MultiIndex.from_product(
            [_tp_order, _tp_order, range(datawrapper.n_industries)],
            names=datawrapper.origin_trade_proportions.index.names,
        )
        _origin_tp = datawrapper.origin_trade_proportions.reindex(_tp_index).to_numpy()
        _destin_tp = datawrapper.destination_trade_proportions.reindex(_tp_index).to_numpy()

        goods_market = GoodsMarket.from_data(
            n_industries=datawrapper.n_industries,
            configuration=simulation_configuration.goods_market_configuration,
            goods_market_participants=goods_market_participants,
            origin_trade_proportions=_origin_tp,
            destin_trade_proportions=_destin_tp,
            row_index=row_index,
        )

        timestep = Timestep(year=datawrapper.configuration.year, month=1, increment=datawrapper.time_unit)

        if simulation_configuration.seed is not None:
            np.random.seed(simulation_configuration.seed)
            set_seed(simulation_configuration.seed)

        aggregator = (
            RegionalAggregator(
                aggregation_structure=datawrapper.aggregation_structure,
            )
            if datawrapper.aggregation_structure
            else None
        )

        ts = TimeSeries(
            timesteps=np.array([timestep.year, timestep.month]),
        )

        return cls(
            countries=countries,
            rest_of_the_world=rest_of_the_world,
            goods_market=goods_market,
            exchange_rates=exchange_rates,
            timestep=timestep,
            configuration=deepcopy(simulation_configuration),
            initial_year=datawrapper.configuration.year,
            ts=ts,
            regional_aggregator=aggregator,
        )

    def reset(self, configuration: Optional[SimulationConfiguration] = None) -> None:
        """Reset the simulation to its initial state.

        Resets all simulation components (countries, markets, etc.) to their initial states.
        Optionally accepts a new configuration to modify simulation parameters during reset.

        Args:
            configuration (Optional[SimulationConfiguration]): New configuration to use after reset.
                If None, uses the current configuration.
        """

        if configuration is None:
            configuration = self.configuration

        self.timestep = Timestep(year=self.initial_year, month=1)

        self.rest_of_the_world.reset(configuration.row_configuration)
        self.goods_market.reset(configuration.goods_market_configuration)

        self.exchange_rates.reset()

        for country in self.countries.values():
            country.reset(configuration.country_configurations[country.country_name])

        self.configuration = deepcopy(configuration)

        if configuration.seed is not None:
            np.random.seed(configuration.seed)
            set_seed(configuration.seed)

    @property
    def t_max(self):
        """int: Maximum number of timesteps to simulate."""
        return self.configuration.t_max

    @property
    def random_seed(self):
        """Optional[int]: Random seed used for reproducible simulations."""
        return self.configuration.seed

    def run_prehooks(self, year: int, month: int) -> None:
        """Execute all registered pre-hooks before iteration logic.

        Args:
            year (int): Current year of the simulation
            month (int): Current month of the simulation
        """
        for hook in self.prehooks:
            # Warn if month is not a quarter start (1, 4, 7, 10)
            if month not in [1, 4, 7, 10]:
                hook_name = getattr(hook, "__name__", "unknown_hook")
                logging.warning(
                    f"Pre-hook '{hook_name}' called at month {month}, which is not a quarter start. "
                    "The simulation frequency may be quarterly."
                )
            hook(self, year, month)

    def iterate(self, t: int = 0):
        """Execute one timestep of the simulation.

        Performs a complete iteration of the economic model, including:
        1. Pre-hook execution
        2. Exchange rate updates
        3. Country-level economic processes
        4. Labor market clearing
        5. Housing and credit market clearing
        6. Goods market clearing
        7. Metric updates and recording

        Args:
            t (int): Current timestep index (0-indexed), used for logging/debugging
        """
        print(f"t: {t}, timestep: {self.timestep}") #ts: {self.ts.current("timesteps")}")
        debug = False

        # Execute pre-hooks before any iteration logic
        self.run_prehooks(self.timestep.year, self.timestep.month)

        # Advance the OBPS policy clock to the current calendar year.  The model steps
        # quarterly while the carbon price and benchmark tightening are annual, so this
        # catches the policy up rather than advancing it once per timestep.
        for country in self.countries.values():
            if getattr(country, "obps", None) is not None:
                while country.obps.current_year < self.timestep.year:
                    country.obps.update()

        # Update taxation policies for new timestep
        if self.timestep.month == 1:
            for country in self.countries.values():
                country.iterate_policies(self.timestep.year)

        # Update individual states that use fin data for new timestep
        for country in self.countries.values():
            if country.use_extended_PIT and country.country_name == 'CAN_BC':  # Only used for BC
                country.update_states_from_data(self.timestep.year) # NOTE: incomes change every timestep - even though the donation data is yearly

        # self.exchange_rates.set_current_exchange_rates(current_year=self.timestep.year)

        # One national inflation expectation, shared by every province.
        #
        # Each province otherwise forecasts inflation from its OWN prices, and firms pass
        # that straight back into those prices (price_setting_speed_gf = 1.0), so prices ->
        # own PPI -> own expectation -> prices is a closed per-province loop with no anchor.
        # Measured consequence: provincial price LEVELS compound apart, reaching a 3.5x
        # spread by 2050 with 91% of Ontario's industries above 1.5x its Current Measures
        # level while 90% of Saskatchewan's sit below 0.8x -- a province-wide drift with no
        # economic driver, which fed straight into real GDP via the deflator.
        #
        # Sharing the expectation breaks the per-province loop while KEEPING full
        # pass-through, so firms still respond to inflation; they just cannot bootstrap
        # their own province's price level away from everyone else's.
        #
        # Computed from the PREVIOUS step's estimates, which are all available here before
        # any country runs `estimation_phase` this step. That is deliberate: it avoids
        # splitting the country loop below, and reordering that loop would change the RNG
        # draw sequence and therefore every result. A one-quarter lag on an expectation is
        # realistic in any case. Weighted by production, so Ontario counts for more
        # than PEI.
        national_ppi_expectation = None
        if getattr(self, "national_inflation_expectation", False):
            weights, values = [], []
            for _c in self.countries.values():
                try:
                    v = float(np.asarray(_c.economy.ts.current("estimated_ppi_inflation")).ravel()[0])
                    w = float(np.nansum(np.asarray(_c.firms.ts.current("production"), dtype=float)))
                except (KeyError, AttributeError, IndexError, ValueError):
                    continue
                if np.isfinite(v) and np.isfinite(w) and w > 0:
                    values.append(v)
                    weights.append(w)
            if values:
                total = float(np.sum(weights))
                national_ppi_expectation = (
                    float(np.dot(values, weights) / total) if total > 0 else float(np.mean(values))
                )

        for ind, country in enumerate(self.countries.values()):
            exchange_rate = self.exchange_rates.get_current_exchange_rates_from_usd_to_lcu(
                country_name=country.country_name,
                current_year=self.timestep.year,
                prev_inflation=country.economy.ts.current("ppi_inflation")[0],
                prev_growth=country.economy.ts.current("total_growth")[0],
            )
            logging.info("Country: %s", country.country_name)
            country.initialisation_phase(exchange_rate_usd_to_lcu=exchange_rate)
            country.estimation_phase()
            if national_ppi_expectation is not None:
                # Overrides the province's own estimate for every consumer of it -- prices,
                # wages, planning and government -- rather than prices alone, because a
                # province forecasting one inflation rate for wages and another for prices
                # would be less coherent, not more.
                country.economy.ts.override_current(
                    "estimated_ppi_inflation", [national_ppi_expectation]
                )
            country.target_setting_phase()
            country.clear_labour_market()
            if debug: print("\tupdate_planning_metrics(): " + country.country_name)
            country.update_planning_metrics(self.timestep)

        if self.regional_aggregator:
            logging.info("Synchronising central banks across regions")
            self.regional_aggregator.sync_central_banks(self.countries)

        for ind, country in enumerate(self.countries.values()):
            # Clearing the housing and the credit market
            logging.info("Clearing the housing and the credit market")
            country.prepare_housing_market_clearing()
            country.clear_housing_market()
            country.prepare_credit_market_clearing()
            country.clear_credit_market()
            country.process_housing_market_clearing()
            country.process_credit_market_clearing()

            # Prepare goods market clearing
            logging.info("Prepare goods market clearing")
            country.prepare_goods_market_clearing()

        # Prepare goods market clearing
        logging.info("Prepare goods market clearing (ROW)")

        # Prepare goods market clearing
        aggregate_country_production_index = self.production_price_index
        total_real_production = self.total_real_production
        if total_real_production > 0:
            self.aggregate_country_price_index = self.aggregate_nominal_production / total_real_production
        # Residual export targeting needs domestic absorption, which only this layer can
        # see: it spans every country's output and the exports ROW took out of it. Supplied
        # with a ONE-PERIOD LAG -- using the current period would make the export target
        # depend on a market clearing that has not happened yet.
        self._update_row_domestic_absorption()
        self.rest_of_the_world.update_planning_metrics(
            aggregate_country_production_index=aggregate_country_production_index,
            aggregate_country_price_index=self.aggregate_country_price_index,
        )

        logging.info("Clearing the goods market")
        # Clearing the goods market
        self.goods_market.prepare()
        self.goods_market.clear()
        self.goods_market.record()

        logging.info("Updating metrics")
        # After goods market clearing
        self.rest_of_the_world.record_bought_goods()
        for country in self.countries.values():
            if debug: print("\tupdate_realised_metrics: " + country.country_name)
            country.update_realised_metrics(self.timestep)
            country.update_population_structure()

        # Next month
        self.timestep.step()
        self.ts.timesteps.append(np.array([self.timestep.year, self.timestep.month]))   # Store timestep timeseries

    @property
    def aggregate_nominal_production(self) -> float:
        """float: Total nominal production across all countries in the simulation."""
        return np.sum(
            [
                (
                    self.countries[c].firms.ts.current("price")
                    / self.countries[c].firms.ts.initial("price")
                    * (self.countries[c].firms.ts.current("production") + self.countries[c].firms.ts.prev("inventory"))
                ).sum()
                for c in self.countries.keys()
            ]
        )

    @property
    def total_real_production(self) -> float:
        """float: Total real (quantity) production across all countries."""
        return np.sum(
            [
                (self.countries[c].firms.ts.current("production") + self.countries[c].firms.ts.prev("inventory")).sum()
                for c in self.countries.keys()
            ]
        )

    @property
    def production_price_index(self) -> float:
        """float: Aggregate production price index across all countries."""
        current_production = [self.countries[c].firms.ts.current("production").sum() for c in self.countries.keys()]
        initial_production = [self.countries[c].firms.ts.initial("production").sum() for c in self.countries.keys()]
        return np.sum(current_production) / np.sum(initial_production)

    def run(self) -> None:
        """Run the complete simulation for the configured number of timesteps.

        Executes the simulation from the current state until t_max iterations
        have been completed. Each iteration represents one time period in the model.
        """
        remaining = self.t_max - self.steps_completed
        if remaining > 0:
            self.run_steps(remaining)

    @property
    def steps_completed(self) -> int:
        """Number of :meth:`iterate` calls completed since the initial state."""
        first_country = next(iter(self.countries.values()))
        history = first_country.economy.ts.historic("gdp_output")
        return max(len(history) - 1, 0)

    def run_steps(self, n_steps: int, *, start_t: int | None = None) -> None:
        """Advance the simulation by *n_steps* timesteps from its current state."""
        if n_steps <= 0:
            return
        base_t = self.steps_completed if start_t is None else start_t
        for i in range(n_steps):
            self.iterate(base_t + i)

    def run_until_total_steps(self, total_steps: int) -> None:
        """Run until ``steps_completed == total_steps``."""
        remaining = total_steps - self.steps_completed
        if remaining > 0:
            self.run_steps(remaining)

    def save_random_seed(self, h5_file: h5py.File) -> None:
        """Save the random seed to the HDF5 file metadata.

        Args:
            h5_file (h5py.File): Open HDF5 file to save to
        """
        if self.random_seed:
            h5_file.attrs["random_seed"] = self.random_seed
        else:
            h5_file.attrs["random_seed"] = "no_seed"

    def save_configuration(self, h5_file: h5py.File) -> None:
        """Save the simulation configuration to the HDF5 file metadata.

        Args:
            h5_file (h5py.File): Open HDF5 file to save to
        """
        conf_string = self.configuration.model_dump()
        h5_file.attrs["configuration"] = str(conf_string)

    def iter_agents(self):
        """Yield every `Agent` in the simulation, including the rest of the world.

        Walks each country's attributes rather than naming the agent collections, so a
        country gaining an agent type does not silently fall out of the sweep.
        """
        seen = set()
        candidates = [self.rest_of_the_world]
        for country in self.countries.values():
            candidates.extend(vars(country).values())
        for candidate in candidates:
            if isinstance(candidate, Agent) and id(candidate) not in seen:
                seen.add(id(candidate))
                yield candidate

    def set_agent_history_limit(self, limit: int | None) -> None:
        """Cap the goods-market transaction history every agent retains.

        Those per-agent, per-counterparty series are 97.3% of the simulation's memory on
        a long provincial run and nothing reads their history (see `Agent`), so capping
        them makes the footprint flat in the horizon instead of linear.

        `None` restores the default of keeping every step, which is required for
        `save`: a trimmed run cannot write a complete HDF5 export, and callers that
        enable both should be rejected rather than silently write short series.

        Args:
            limit (int | None): Steps to retain, or None for unlimited.  Must be at
                least 2 so `current()` and `prev()` still resolve.

        Raises:
            ValueError: If *limit* is below 2.
        """
        if limit is not None and limit < 2:
            raise ValueError(
                f"history limit must be at least 2 so current() and prev() resolve, got {limit}"
            )
        for agent in self.iter_agents():
            agent.history_limit = limit

    def _update_row_domestic_absorption(self) -> None:
        """Real production the home economy keeps, by industry = production - exports.

        A no-op unless a linkage has pinned some industry, so it costs nothing in a normal
        run. Both terms are REAL: `production` is a real quantity and ROW's `exports_real`
        is the real amount it bought, so the difference is what stayed home.
        """
        row = self.rest_of_the_world
        try:
            n = len(next(iter(self.countries.values())).firms.industries)
            production = np.zeros(n)
            price_num = np.zeros(n)
            for country in self.countries.values():
                industry = np.asarray(country.firms.states["Industry"])
                prod = np.asarray(country.firms.ts.current("production"), dtype=float).ravel()
                np.add.at(production, industry, prod)
                price_f = np.asarray(country.firms.ts.current("price"), dtype=float).ravel()
                np.add.at(price_num, industry, prod * price_f)
            # National production-weighted market price per industry.  ROW uses it ONLY
            # for the industries opted in via set_real_terms_export_industries (sector D
            # today); every other pin keeps ROW's aggregate-indexed price, which the
            # fix1b A/B showed is load-bearing for the fossil budgets.
            row.set_market_prices(np.divide(
                price_num, production, out=np.zeros(n), where=production > 0))
            # Base production is captured at the FIRST STEP, unconditionally -- NOT the
            # first time an index arrives. The linkage's first milestone is 2020 while the
            # index is anchored to the simulation start (2014), so capturing it lazily
            # would multiply a 2014-anchored ratio by a 2020 base. That is the same
            # anchor mismatch that already made this feature move demand the wrong way
            # once; both ends are now tied to the simulation start by construction and do
            # not depend on which milestones the linkage happens to write.
            if getattr(row, "_production_base", None) is None:
                row.set_production_base(production.copy())
            # Export overlays: 5g (province price relative to the NATIONAL price of the good)
            # and 5m (relative to the WORLD price; the national purchase can grow).  Each
            # returns its per-province origin multipliers; the goods market gets their
            # product, so the two can be on together (they then compound on the split).
            row_mults = []
            if getattr(row, "_export_price_elasticity", None) is not None:
                m = self._update_export_price_elasticity(production, price_num)
                if m:
                    row_mults.append(m)
            if getattr(row, "_row_export_elasticity", None) is not None:
                m = self._update_row_export_elasticity(production, price_num)
                if m:
                    row_mults.append(m)
            if row_mults:
                combined = {}
                for m in row_mults:
                    for name, arr in m.items():
                        combined[name] = combined[name] * arr if name in combined else np.array(arr, dtype=float)
                clearer = self.goods_market.functions.get("clearing")
                if clearer is not None and hasattr(clearer, "set_row_origin_multipliers"):
                    clearer.set_row_origin_multipliers(combined)
            if getattr(row, "_export_demand_index", None) is None:
                return
            # Countries' EXPORTS, deflated to real. NOT `row.ts.exports_real`, which is
            # what ROW SELLS to the countries -- their imports. `record_bought_goods` sets
            # it from `real_amount_sold`; the name says exports, the definition does not.
            # Using it overstated absorption ~4x (39.2bn/yr against an actual 10.1bn).
            #
            # HISTORY, so this is not flip-flopped again: this correction was tried once
            # while production was still demand-determined and made results markedly worse
            # (oil +10.4% -> +46.7%, national output 3,933 -> 4,098bn), because a larger
            # export target then inflated production itself. With production driven by
            # `exogenous_fossil_production` that feedback is cut: production is fixed by
            # the external path, so absorption only decides the SPLIT between domestic use
            # and exports. The correction is safe in that configuration and wrong-headed
            # without it.
            exports_real = np.zeros_like(production)
            for country in self.countries.values():
                industry = np.asarray(country.firms.states["Industry"])
                nominal = np.asarray(
                    country.economy.ts.current("exports"), dtype=float).ravel()
                if nominal.shape != production.shape:
                    continue
                prod_f = np.asarray(
                    country.firms.ts.current("production"), dtype=float).ravel()
                price_f = np.asarray(
                    country.firms.ts.current("price"), dtype=float).ravel()
                num = np.zeros_like(production)
                den = np.zeros_like(production)
                np.add.at(num, industry, prod_f * price_f)
                np.add.at(den, industry, prod_f)
                price = np.divide(num, den, out=np.ones_like(num), where=den > 0)
                exports_real += np.divide(nominal, price, out=np.zeros_like(nominal),
                                          where=price > 0)
            row.set_domestic_absorption(np.maximum(production - exports_real, 0.0))
        except Exception as exc:  # noqa: BLE001 - never break the run for a diagnostic input
            logging.getLogger(__name__).warning(
                "Could not compute domestic absorption for export pinning: %s", exc)

    def _update_export_price_elasticity(self, production: np.ndarray, price_num: np.ndarray) -> None:
        """Per-province multipliers for the price-elastic export demand (WTC 2026-10-17).

        For each opted-in industry i (``RestOfTheWorld.set_export_price_elasticity``) and
        province p:  m_p,i = (P_p,i / P_ref,i) ** (-epsilon), with P_p,i the province's
        production-weighted firm price this step and P_ref,i the national
        production-weighted price, BOTH divided by their own value at the first step this
        ran -- so m = 1 at the start and in any run where every province's price moves
        together.  M_i = sum_p s_p,i m_p,i with s_p,i the province's share of last step's
        realised real exports of i (production share until exports exist).  M scales ROW's
        nominal budget for i; the m_p,i re-divide it between provinces through the goods
        market's ROW-destination origin shares (``set_row_origin_multipliers``), so
        province p's export quantity moves by m_p,i relative to the un-scaled split.
        Same one-step lag as the absorption above.  Never breaks the run: errors are
        logged and the previous multipliers stay.
        """
        row = self.rest_of_the_world
        log = logging.getLogger(__name__)
        cfg = getattr(row, "_export_price_elasticity", None)
        if cfg is None:
            return
        indices, epsilon = cfg
        n = production.shape[0]
        sel = np.zeros(n, dtype=bool)
        for i in indices:
            if 0 <= int(i) < n:
                sel[int(i)] = True
        if not sel.any():
            return
        # National reference price (production-weighted), 1.0 where nothing is produced.
        p_ref = np.divide(price_num, production, out=np.ones(n), where=production > 0)
        names = list(self.countries.keys())
        p_prov = {}
        prod_prov = {}
        exports_prov = {}
        for name, country in self.countries.items():
            industry = np.asarray(country.firms.states["Industry"])
            prod_f = np.asarray(country.firms.ts.current("production"), dtype=float).ravel()
            price_f = np.asarray(country.firms.ts.current("price"), dtype=float).ravel()
            num = np.zeros(n)
            den = np.zeros(n)
            np.add.at(num, industry, prod_f * price_f)
            np.add.at(den, industry, prod_f)
            p_prov[name] = np.divide(num, den, out=np.ones(n), where=den > 0)
            prod_prov[name] = den
            x = np.zeros(n)
            try:
                sold = np.nan_to_num(np.asarray(
                    country.firms.ts.current("real_amount_sold_to_ROW"), dtype=float).ravel())
                np.add.at(x, industry, sold)
            except Exception:  # noqa: BLE001 - series absent on an old checkpoint
                pass
            exports_prov[name] = x
        refs = getattr(self, "_epx_reference_prices", None)
        if refs is None:
            refs = {"__national__": p_ref.copy(), **{k: v.copy() for k, v in p_prov.items()}}
            self._epx_reference_prices = refs
            log.info(
                "export price elasticity: reference prices captured at step %d for industries %s",
                self.steps_completed, sorted(int(i) for i in indices))
        rel_ref = np.divide(p_ref, refs["__national__"], out=np.ones(n),
                            where=refs["__national__"] > 0)
        mult = {}
        for name in names:
            rel_p = np.divide(p_prov[name], refs.get(name, p_prov[name]), out=np.ones(n),
                              where=refs.get(name, p_prov[name]) > 0)
            ratio = np.divide(rel_p, rel_ref, out=np.ones(n), where=rel_ref > 0)
            m = np.ones(n)
            ok = sel & np.isfinite(ratio) & (ratio > 0.0) & (prod_prov[name] > 0.0)
            # Bounded: a province whose price index has drifted far from the national one
            # (the small chemicals producers, 1.2-1.5x) must not go to zero or to 100x.
            m[ok] = np.clip(ratio[ok] ** (-float(epsilon)), 0.2, 5.0)
            mult[name] = m
        # National scale: export-share-weighted mean of the province multipliers.
        tot_x = np.zeros(n)
        for name in names:
            tot_x += exports_prov[name]
        scale = np.ones(n)
        for g in np.flatnonzero(sel):
            if tot_x[g] > 0.0:
                scale[g] = sum(exports_prov[nm][g] / tot_x[g] * mult[nm][g] for nm in names)
            elif production[g] > 0.0:
                scale[g] = sum(prod_prov[nm][g] / production[g] * mult[nm][g] for nm in names)
        row.set_export_elasticity_scale(scale)
        self._epx_calls = getattr(self, "_epx_calls", 0) + 1
        if self._epx_calls % 4 == 1:
            codes = list(next(iter(self.countries.values())).firms.industries)
            for g in np.flatnonzero(sel):
                log.info(
                    "export price elasticity %s (eps=%.2f): M=%.4f, m by province %s",
                    codes[g] if g < len(codes) else g, float(epsilon), float(scale[g]),
                    {nm[-2:]: round(float(mult[nm][g]), 3) for nm in names})
        return mult

    def _update_row_export_elasticity(self, production: np.ndarray, price_num: np.ndarray) -> dict:
        """Per-province multipliers for the REAL-price-elastic export demand (WTC 2026-10-17, doc 5m).

        For each opted-in industry s (``RestOfTheWorld.set_row_export_elasticity``) and
        province p:  m_p,s = (P_p,s / P_world,s) ** (-sigma_s), with P_p,s the province's
        production-weighted firm price this step and P_world,s the world price of the good --
        ROW's own offered price ``price_in_lcu[s]`` (reference "row"; it follows the countries'
        aggregate price index, so the ratio is the sector's price relative to the economy's)
        or the national production-weighted price (reference "national", the 5g form) -- BOTH
        divided by their own value at the first step this ran, so m = 1 at the start and
        wherever the two have moved together.  M_s = sum_p s_p,s m_p,s with s_p,s the
        province's share of last step's realised real ROW sales of s (production share until
        sales exist), bounded to [1/cap, cap].  M_s scales ROW's nominal budget for s (so the
        national real purchase is M_s times its base path); the m_p,s re-divide it between
        provinces through the goods market's ROW-destination origin shares, so province p's
        quantity moves by m_p,s relative to the unscaled split.  Same one-step lag as the
        absorption above.  Returns the per-province multipliers for the clearer; the budget
        scale goes to ROW directly.  Logged per sector every four steps (M raw and bounded,
        the reference index, m by province).
        """
        row = self.rest_of_the_world
        log = logging.getLogger(__name__)
        cfg = getattr(row, "_row_export_elasticity", None)
        if cfg is None:
            return {}
        sigma_by_industry, reference, cap = cfg
        n = production.shape[0]
        sigma = np.zeros(n)
        for i, v in sigma_by_industry.items():
            if 0 <= int(i) < n:
                sigma[int(i)] = float(v)
        sel = sigma > 0.0
        if not sel.any():
            return {}
        # Doc 5r: inert until the reference step (references captured there, not at step 0).
        ref_step = int(getattr(row, "_row_export_elasticity_reference_step", 0) or 0)
        if self.steps_completed < ref_step:
            row.set_row_export_elasticity_scale(None)
            return {}
        # World price per industry.
        if reference == "row":
            try:
                p_world = np.asarray(row.ts.current("price_in_lcu"), dtype=float).ravel()
            except Exception:  # noqa: BLE001 - before the first ROW price exists
                p_world = np.ones(n)
            if p_world.shape[0] != n:
                p_world = np.ones(n)
        else:
            p_world = np.divide(price_num, production, out=np.ones(n), where=production > 0)
        p_world = np.where(np.isfinite(p_world) & (p_world > 0.0), p_world, 1.0)
        names = list(self.countries.keys())
        p_prov, prod_prov, exports_prov = {}, {}, {}
        for name, country in self.countries.items():
            industry = np.asarray(country.firms.states["Industry"])
            prod_f = np.asarray(country.firms.ts.current("production"), dtype=float).ravel()
            price_f = np.asarray(country.firms.ts.current("price"), dtype=float).ravel()
            num = np.zeros(n)
            den = np.zeros(n)
            np.add.at(num, industry, prod_f * price_f)
            np.add.at(den, industry, prod_f)
            p_prov[name] = np.divide(num, den, out=np.ones(n), where=den > 0)
            prod_prov[name] = den
            x = np.zeros(n)
            try:
                sold = np.nan_to_num(np.asarray(
                    country.firms.ts.current("real_amount_sold_to_ROW"), dtype=float).ravel())
                np.add.at(x, industry, sold)
            except Exception:  # noqa: BLE001 - series absent on an old checkpoint
                pass
            exports_prov[name] = x
        refs = getattr(self, "_rowe_reference_prices", None)
        if refs is None:
            refs = {"__world__": p_world.copy(), **{k: v.copy() for k, v in p_prov.items()}}
            self._rowe_reference_prices = refs
            log.info(
                "row export elasticity: reference prices captured at step %d for industries %s "
                "(world price = %s)", self.steps_completed,
                sorted(int(i) for i in sigma_by_industry), reference)
        rel_world = np.divide(p_world, refs["__world__"], out=np.ones(n), where=refs["__world__"] > 0)
        mult = {}
        for name in names:
            ref_p = refs.get(name, p_prov[name])
            rel_p = np.divide(p_prov[name], ref_p, out=np.ones(n), where=ref_p > 0)
            ratio = np.divide(rel_p, rel_world, out=np.ones(n), where=rel_world > 0)
            m = np.ones(n)
            ok = sel & np.isfinite(ratio) & (ratio > 0.0) & (prod_prov[name] > 0.0)
            # Bounded per province as in 5g: a drifted small producer must not go to 0 or 100x.
            m[ok] = np.clip(ratio[ok] ** (-sigma[ok]), 0.2, 5.0)
            mult[name] = m
        tot_x = np.zeros(n)
        for name in names:
            tot_x += exports_prov[name]
        raw = np.ones(n)
        for g in np.flatnonzero(sel):
            if tot_x[g] > 0.0:
                raw[g] = sum(exports_prov[nm][g] / tot_x[g] * mult[nm][g] for nm in names)
            elif production[g] > 0.0:
                raw[g] = sum(prod_prov[nm][g] / production[g] * mult[nm][g] for nm in names)
        scale = np.where(sel, np.clip(raw, 1.0 / cap, cap), 1.0)
        row.set_row_export_elasticity_scale(scale)
        self._rowe_calls = getattr(self, "_rowe_calls", 0) + 1
        if self._rowe_calls % 4 == 1:
            codes = list(next(iter(self.countries.values())).firms.industries)
            for g in np.flatnonzero(sel):
                log.info(
                    "row export elasticity %s (sigma=%.2f, ref=%s): M=%.4f (raw %.4f, bound [%.3f, %.3f]), "
                    "world index %.4f, m by province %s",
                    codes[g] if g < len(codes) else g, float(sigma[g]), reference, float(scale[g]),
                    float(raw[g]), 1.0 / cap, cap, float(rel_world[g]),
                    {nm[-2:]: round(float(mult[nm][g]), 3) for nm in names})
        return mult

    def save_timesteps(self, h5_file: h5py.File) -> None:
        """Save simulation timesteps to the HDF5 file metadata.

        Args:
            h5_file (h5py.File): Open HDF5 file to save to
        """
        group = h5_file.create_group("simulation")
        name = "timesteps"
        try:
            ts_data = np.array(self.ts.historic(name))
            self.ts.write_field_to_h5(ts_data, name, group)
        except ValueError:
            logging.error("inhomogeneous shape", group, name)
            for i in range(len(self.ts.historic(name))):
                logging.error(self.ts.historic(name)[i].shape)

    def save(self, save_dir: Path | str, file_name: str):
        """Save the complete simulation state to an HDF5 file.

        Saves all simulation data including country states, market states,
        configuration, and random seed state to a file for later analysis
        or continuation.

        Args:
            save_dir (Path | str): Directory to save the file in
            file_name (str): Name of the output file
        """
        if isinstance(save_dir, str):
            save_dir = Path(save_dir)
        with h5py.File(save_dir / file_name, "w") as f:
            self.save_random_seed(f)
            self.save_configuration(f)
            self.save_timesteps(f)
            # self.exchange_rates.save_to_h5(f)
            self.rest_of_the_world.save_to_h5(f)
            self.goods_market.save_to_h5(f)
            for country in self.countries.values():
                country.save_to_h5(f)

    def save_selective(self, countries, agents, save_dir: Path | str, file_name: str):
        """Save the complete simulation state to an HDF5 file.

        Saves all simulation data including for a limited subset of country and agent states including 
        configuration and random seed state to a file for later analysis
        or continuation.

        Args:
            save_dir (Path | str): Directory to save the file in
            countries (list[str]): List of countries to save
            agents (list[str]): List of agents to save
            file_name (str): Name of the output file
        """
        if isinstance(save_dir, str):
            save_dir = Path(save_dir)
        with h5py.File(save_dir / file_name, "w") as f:
            self.save_random_seed(f)
            self.save_configuration(f)
            self.save_timesteps(f)
            # self.exchange_rates.save_to_h5(f)
            if countries is not None:
                if 'ROW' in countries:
                    self.rest_of_the_world.save_to_h5(f)
            else:
                self.rest_of_the_world.save_to_h5(f)
            self.goods_market.save_to_h5(f)
            for country in self.countries.values():

                if countries is not None:
                    if country.country_name in countries:
                        print(country.country_name)
                        country.save_to_h5_selective(agents, f)
                else:
                    country.save_to_h5(f)

    def save_selective_timeseries(self, ts_list, save_dir: Path | str, file_name: str):
        """Save the selected simulation states to an HDF5 file.

        Saves only specific timeseries simulation data. Includes 
        configuration and random seed state to a file for later analysis
        or continuation.

        Args:
            save_dir (Path | str): Directory to save the file in
            ts_list (list[str]): List of timeseries to save
            file_name (str): Name of the output file
        """
        debug = False

        countries = []
        agents = []
        variables = []
        for ts_name in ts_list:
            # find '/' in ts_name
            str_indices = []
            str_start = 0
            while True:
                idx = ts_name.find('/', str_start)
                if idx == -1:
                    break
                str_indices.append(idx)
                str_start = idx + len('/')
        
            # identify components
            countries.append(ts_name[: str_indices[0]])
            agents.append(ts_name[str_indices[0] + 1 : str_indices[1]])
            variables.append(ts_name[str_indices[1] + 1:])
        
            if debug: print(f"Save -> country: {countries[-1]} agent: {agents[-1]} variable: {variables[-1]}")

        if isinstance(save_dir, str):
            save_dir = Path(save_dir)
        with h5py.File(save_dir / file_name, "w") as f:
            self.save_random_seed(f)
            self.save_configuration(f)
            self.save_timesteps(f)
            # self.exchange_rates.save_to_h5(f)
            if countries is not None:
                if 'ROW' in countries:
                    self.rest_of_the_world.save_to_h5(f)
            else:
                self.rest_of_the_world.save_to_h5(f)
            self.goods_market.save_to_h5(f)
            for country in self.countries.values():

                if countries is not None:
                    if country.country_name in countries:
                        country.save_to_h5_selective_timeseries(countries, agents, variables, f)
                else:
                    country.save_to_h5(f)


    def shallow_df_dict(self):
        """Create a dictionary of shallow (summary) DataFrames for each country.

        Returns:
            dict: Dictionary mapping country codes to summary DataFrames
        """
        df_dict = {country: self.countries[country].shallow_output() for country in self.countries}
        return df_dict

    def shallow_hdf_save(self, save_dir: Path | str, file_name: str):
        """Save a simplified version of the simulation results to an HDF5 file.

        Saves summary statistics and key metrics for each country, using less
        storage space than a full save.

        Args:
            save_dir (Path | str): Directory to save the file in
            file_name (str): Name of the output file
        """
        if isinstance(save_dir, str):
            save_dir = Path(save_dir)
        for country_name, country in self.countries.items():
            df = country.shallow_output()
            industry_df = country.firms.industries_dataframe
            df.to_hdf(save_dir / file_name, key=country_name, mode="a")
            industry_df.to_hdf(save_dir / file_name, key=f"{country_name}_industries", mode="a")
            # Compact per-industry time series for diagnostics.  Best-effort: a
            # failure here must never break the (convergence-critical) shallow save.
            try:
                for field, field_df in country.firms.industry_timeseries_dataframes().items():
                    field_df.to_hdf(save_dir / file_name, key=f"{country_name}_firms_{field}", mode="a")
            except Exception as exc:  # noqa: BLE001 - diagnostics are non-critical
                logging.getLogger(__name__).warning(
                    "Per-industry diagnostic export failed for %s: %s", country_name, exc
                )
        # Demand decomposition for any good: who buys it, per timestep.  The overshoot
        # investigation needs demand for a good attributed across purchaser classes
        # (firms' intermediate use, firms' capital purchases, household consumption,
        # household investment, exports) -- the aggregate series cannot say which class
        # drives a divergence.
        #
        # UNITS ARE MIXED and every key therefore carries an explicit _real / _nominal
        # suffix.  Firms' series are real amounts; household, government and trade series
        # are nominal LCU and must be deflated by the good's price before being compared
        # with, or added to, the real ones.  This was documented only in a comment here
        # and was duly missed in analysis: deflating the already-real firm series made
        # sector D's firm intermediate demand read +0.1% (Current Measures) and +8.4%
        # (Net-zero) when it is +21.9% and +28.6%, and the purchaser identity came to
        # 79-87% of production instead of ~100%.  With the units applied correctly the
        # identity closes to 99.3-101.0%.  The suffix travels with the data; a comment
        # does not.
        try:
            import pandas as pd

            for country_name, country in self.countries.items():
                cols = list(country.firms.industries)
                for key, arr in (
                    ("firms_intermediate_bought_by_good_real",
                     np.array(country.firms.ts.historic("real_amount_bought_as_intermediate_inputs")).sum(axis=1)),
                    ("firms_capital_bought_by_good_real",
                     np.array(country.firms.ts.historic("real_amount_bought_as_capital_goods")).sum(axis=1)),
                    ("households_consumption_by_good_nominal",
                     np.array(country.households.ts.historic("industry_consumption"))),
                    ("households_investment_by_good_nominal",
                     np.array(country.households.ts.historic("investment")).sum(axis=1)),
                    # Government buys goods too.  Omitting it made the 2020 purchase
                    # total 4.2% short of supply, which biased every growth rate computed
                    # off that base upward -- the identity closes to 1.00 once included.
                    ("government_consumption_by_good_nominal",
                     np.array(country.government_entities.ts.historic("consumption_in_usd"))),
                    ("exports_by_good_nominal", np.array(country.economy.ts.historic("exports"))),
                    ("imports_by_good_nominal", np.array(country.economy.ts.historic("imports"))),
                ):
                    if arr.ndim != 2 or arr.shape[1] != len(cols):
                        continue
                    pd.DataFrame(np.nan_to_num(arr), columns=cols).to_hdf(
                        save_dir / file_name, key=f"{country_name}_{key}", mode="a"
                    )
            # Household finance and government debt per step, to read who carries an
            # investment programme's cost (owner- vs debt-financed) and any crowding out.
            for country_name, country in self.countries.items():
                hh, cg = country.households.ts, country.central_government.ts
                deposits = [np.asarray(d, dtype=float) for d in hh.historic("wealth_deposits")]
                n = min(len(deposits), len(hh.historic("total_consumption")),
                        len(hh.historic("income")), len(cg.historic("debt")))
                frame = pd.DataFrame({
                    "income": [float(np.sum(x)) for x in hh.historic("income")[-n:]],
                    "consumption": [float(np.ravel(x)[0]) for x in hh.historic("total_consumption")[-n:]],
                    "investment": [float(np.sum(x)) for x in hh.historic("investment")[-n:]],
                    "deposits": [float(d.sum()) for d in deposits[-n:]],
                    "share_in_overdraft": [float(np.mean(d < 0.0)) for d in deposits[-n:]],
                    "government_debt": [float(np.ravel(x)[0]) for x in cg.historic("debt")[-n:]],
                })
                frame.to_hdf(save_dir / file_name, key=f"{country_name}_household_finance", mode="a")
            # Capital purchases by the INVESTING industry -- i.e. GFCF by sector.
            # `firms_capital_bought_by_good_real` above is indexed by the good BOUGHT and
            # summed over buyers, so it cannot say which sector is doing the investing.
            # That gap made it impossible to answer "how much is being invested in the
            # grid", which is the first question anyone asks of a transition scenario:
            # sector D's own investment simply was not in the file.
            for country_name, country in self.countries.items():
                arr = np.array(country.firms.ts.historic("real_amount_bought_as_capital_goods"))
                if arr.ndim != 3:
                    continue
                industry_idx = np.asarray(country.firms.states["Industry"])
                cols = list(country.firms.industries)
                # sum over the GOOD axis, group by the INVESTING firm's industry
                by_firm = np.nan_to_num(arr).sum(axis=2)
                mat = np.zeros((by_firm.shape[0], len(cols)))
                for t in range(by_firm.shape[0]):
                    np.add.at(mat[t], industry_idx, by_firm[t])
                pd.DataFrame(mat, columns=cols).to_hdf(
                    save_dir / file_name,
                    key=f"{country_name}_firms_gfcf_by_industry_real", mode="a",
                )

            # For linkage-owned goods (the energy bundle), also split firms' intermediate
            # purchases by the CONSUMING industry -- the class totals above cannot say
            # whether one linked sector's coefficient path drives an aggregate divergence.
            for country_name, country in self.countries.items():
                owned = getattr(country.firms, "_linkage_owned_pairs", None)
                if not owned:
                    continue
                goods = sorted({j for prs in owned.values() for (_i, j) in prs})
                arr = np.array(country.firms.ts.historic("real_amount_bought_as_intermediate_inputs"))
                if arr.ndim != 3:
                    continue
                industry_idx = np.asarray(country.firms.states["Industry"])
                cols = list(country.firms.industries)
                for j in goods:
                    mat = np.zeros((arr.shape[0], len(cols)))
                    for i in range(len(cols)):
                        sel = industry_idx == i
                        if sel.any():
                            mat[:, i] = np.nan_to_num(arr[:, sel, j]).sum(axis=1)
                    pd.DataFrame(mat, columns=cols).to_hdf(
                        save_dir / file_name,
                        key=f"{country_name}_intermediate_{cols[j]}_by_industry",
                        mode="a",
                    )
        except Exception as exc:  # noqa: BLE001 - diagnostics are non-critical
            logging.getLogger(__name__).warning("Demand-decomposition export failed: %s", exc)

        # Realised sales split by BUYER country: the origin-destination matrix, per good,
        # per timestep.  Trade proportions and the ROW split only *steer* clearing --
        # they "influence but do not strictly determine actual trade flows" -- so a run
        # that routes electricity geographically cannot be verified from the inputs.
        # It has to be measured on the output side, and nothing here previously carried
        # it: `exports_by_good_nominal` is summed over destinations, and the
        # per-destination series that *does* exist
        # (`economy.ts["exports_before_taxes_to_<c>"]`) is NOMINAL and lives only in the
        # multi-GB full save.
        #
        # REAL, and that is the point.  Cross-province electricity is a quantity claim
        # (CER's GW.h), and the nominal aggregates are dominated by ROW, so a nominal
        # series cannot answer "did province A actually ship electricity to province B".
        #
        # The DOMESTIC destination is included (`dest == country_name`), because the
        # export share is sales-abroad / sales-total and the denominator has to come from
        # the same series -- differencing against `firms_real_amount_sold` instead would
        # silently absorb any book-keeping gap into the domestic cell.  As a corollary,
        # summing these frames across destinations reproduces
        # `<country>_firms_real_amount_sold`, which is the identity check to run first.
        #
        # Every good, not just the linkage-owned ones: the frames are (timesteps x
        # industries) and there are n_countries per country, so the whole matrix is a few
        # MB, and scoping it to today's question would just have to be widened again for
        # the next one (C20 and hydrogen).
        try:
            import pandas as pd

            def _sales_by_destination(agent, cols, key_prefix):
                industry_idx = np.asarray(agent.states["Industry"])
                for dest in agent.all_country_names:
                    hist = agent.ts.historic("real_amount_sold_to_" + dest)
                    mat = np.zeros((len(hist), len(cols)))
                    for t, arr in enumerate(hist):
                        # Row 0 is the pre-simulation initial state and is NaN for every
                        # goods-market series; zero it so the frame is summable, and note
                        # that this makes row 0 a 0 where `firms_real_amount_sold` has NaN.
                        values = np.nan_to_num(np.asarray(arr, dtype=float).ravel())
                        np.add.at(mat[t], industry_idx, values)
                    pd.DataFrame(mat, columns=cols).to_hdf(
                        save_dir / file_name, key=f"{key_prefix}_sales_to_{dest}_real", mode="a"
                    )

            industry_cols = None
            for country_name, country in self.countries.items():
                industry_cols = list(country.firms.industries)
                _sales_by_destination(country.firms, industry_cols, country_name)
            # ROW's row of the same matrix: imports into each province BY SOURCE.
            # `row_imports_real` is summed over destinations, so it cannot say which
            # province the import leakage lands in -- the question the import limits were
            # added to answer.  ROW's seller transactors are per-exporter, not per-industry,
            # so they are aggregated through `states["Industry"]` exactly as firms are.
            if industry_cols is not None:
                _sales_by_destination(self.rest_of_the_world, industry_cols, "row")
        except Exception as exc:  # noqa: BLE001 - diagnostics are non-critical
            logging.getLogger(__name__).warning("Sales-by-destination export failed: %s", exc)

        # Units metadata. Mixed real/nominal units in this file have already caused one
        # round of invalid analysis (firm series are REAL, household/government/trade
        # series are NOMINAL), and the naming is not always a reliable guide -- the "CPI"
        # column is a price LEVEL despite coming from a method called
        # `total_cpi_inflation`. A suffix convention helps but does not cover the
        # per-country summary columns, so the units travel as data.
        try:
            import pandas as pd

            units = [
                # key or column, units, basis, note
                ("*_firms_production", "real", "quantity, base-year prices", "per-industry"),
                ("*_firms_production_nominal", "nominal LCU", "current prices", "production x price"),
                ("*_firms_gva_nominal", "nominal LCU", "current prices", "production x price - intermediate costs"),
                ("*_firms_used_intermediate_inputs_costs", "nominal LCU", "current prices", ""),
                ("*_firms_taxes_paid_on_production", "nominal LCU", "current prices", ""),
                ("*_firms_gfcf_by_industry_real", "real", "quantity, base-year prices", "capital bought BY investing industry"),
                ("*_firms_capital_bought_by_good_real", "real", "quantity, base-year prices", "indexed by good BOUGHT, summed over buyers"),
                ("*_firms_intermediate_bought_by_good_real", "real", "quantity, base-year prices", "indexed by good bought"),
                ("*_firms_price", "index", "price per unit", "production-weighted within industry"),
                ("*_firms_number_of_employees", "count", "headcount", "model units, not literal persons"),
                ("*_firms_total_wage", "nominal LCU", "current prices", ""),
                ("*_households_consumption_by_good_nominal", "nominal LCU", "current prices", "deflate by good price before comparing with real series"),
                ("*_households_investment_by_good_nominal", "nominal LCU", "current prices", "as above"),
                ("*_government_consumption_by_good_nominal", "nominal LCU", "current prices", "as above"),
                ("*_exports_by_good_nominal", "nominal LCU", "current prices", "as above"),
                ("*_imports_by_good_nominal", "nominal LCU", "current prices", "as above"),
                ("*_sales_to_<dest>_real", "real", "quantity, base-year prices",
                 "seller country's realised sales by industry to <dest>; sum over <dest> = *_firms_real_amount_sold"),
                ("row_sales_to_<dest>_real", "real", "quantity, base-year prices",
                 "ROW sales into <dest> by industry; sum over <dest> = row_imports_real"),
                ("row_imports_real", "real", "quantity", "ROW sales by industry"),
                ("row_desired_exports_real", "real", "quantity", "offered, before the import cap"),
                ("<country>", "mixed", "see per-column rows below", "per-country summary frame"),
                ("<country>:GDP Output", "nominal LCU", "current prices", ""),
                ("<country>:GDP Expenditure", "nominal LCU", "current prices", ""),
                ("<country>:GDP Income", "nominal LCU", "current prices", ""),
                ("<country>:GDP Output Real", "real LCU", "CPI-deflated, base = first timestep", "nominal / (cpi/cpi[0])"),
                ("<country>:GDP Expenditure Real", "real LCU", "CPI-deflated, base = first timestep", ""),
                ("<country>:GDP Income Real", "real LCU", "CPI-deflated, base = first timestep", ""),
                ("<country>:CPI", "index", "price LEVEL", "NOT a rate, despite the name"),
                ("<country>:PPI", "index", "price LEVEL", "NOT a rate"),
                ("<country>:CFPI", "index", "price LEVEL", "NOT a rate"),
                ("<country>:CPI Inflation Rate", "rate", "per timestep", "fraction, not percent"),
                ("<country>:PPI Inflation Rate", "rate", "per timestep", "fraction, not percent"),
                ("<country>:Unemployment Rate", "rate", "share of labour force", "fraction, not percent"),
                ("<country>:Central Bank Policy Rate", "rate", "per timestep", "fraction, not percent"),
                ("<country>:Imports", "nominal LCU", "current prices", "economy-wide total"),
                ("<country>:Exports", "nominal LCU", "current prices", "economy-wide total"),
                ("<country>_industries", "mapping", "index -> industry code", "row order matches the column order of every per-industry frame"),
            ]
            pd.DataFrame(units, columns=["key", "units", "basis", "note"]).to_hdf(
                save_dir / file_name, key="series_units", mode="a"
            )
        except Exception as exc:  # noqa: BLE001 - metadata is non-critical
            logging.getLogger(__name__).warning("Units metadata export failed: %s", exc)

        # Rest-of-the-world sales by industry == the countries' imports by industry.  The
        # shallow summary otherwise carries only an economy-wide Imports total, which
        # cannot say whether a sector is meeting demand domestically or importing it --
        # the central question for the CER electricity linkage.  Best-effort, as above.
        try:
            import pandas as pd

            row_ts = self.rest_of_the_world.ts
            imports_by_industry = pd.DataFrame(np.array(row_ts.historic("exports_real")))
            imports_by_industry.to_hdf(save_dir / file_name, key="row_imports_real", mode="a")
            # ROW's *offered* exports, as distinct from what it actually sells.  The
            # import cap clamps this quantity, so the two series together are what say
            # whether a non-binding cap means "imports are genuinely constrained" or
            # "the cap is anchored above realised trade and has no teeth".
            desired = pd.DataFrame(np.array(row_ts.historic("desired_exports_real")))
            desired.to_hdf(save_dir / file_name, key="row_desired_exports_real", mode="a")
        except Exception as exc:  # noqa: BLE001 - diagnostics are non-critical
            logging.getLogger(__name__).warning("ROW import export failed: %s", exc)

    def get_country_shallow_output(self, country: str):
        """Get summary statistics for a specific country.

        Args:
            country (str): Country code to get data for

        Returns:
            pd.DataFrame: DataFrame containing summary statistics for the country
        """
        return self.countries[country].shallow_output()

    def get_country_gdp_debug_output(self, country: str):
        """Get detailed GDP breakdown for a specific country.

        Args:
            country (str): Country code to get data for

        Returns:
            pd.DataFrame: DataFrame containing detailed GDP breakdown for the country
        """
        return self.countries[country].gdp_debug_output()

    def get_country_gdp_components_df(self, country: str):
        """Get detailed GDP breakdown for a specific country.

        Args:
            country (str): Country code to get data for

        Returns:
            pd.DataFrame: DataFrame containing detailed GDP breakdown for the country
        """
        return self.countries[country].gdp_components_df


def check_compatibility(
    country_data_configuration: CountryDataConfiguration, country_sim_configuration: CountryConfiguration
) -> bool:
    """Check if data and simulation configurations are compatible for a country.

    Verifies that key parameters in the data configuration match those in the
    simulation configuration to ensure consistency in the model.

    Args:
        country_data_configuration (CountryDataConfiguration): Configuration used in data preprocessing
        country_sim_configuration (CountryConfiguration): Configuration for simulation

    Returns:
        bool: True if configurations are compatible, False otherwise
    """
    firm_data_conf = country_data_configuration.firms_configuration

    firm_sim_reset_params = country_sim_configuration.firms.reset_params

    test_cases = [
        firm_data_conf.initial_inventory_to_input_fraction
        == firm_sim_reset_params["initial_inventory_to_input_fraction"],
        firm_data_conf.capital_inputs_utilisation_rate == firm_sim_reset_params["capital_inputs_utilisation_rate"],
        firm_data_conf.intermediate_inputs_utilisation_rate
        == firm_sim_reset_params["intermediate_inputs_utilisation_rate"],
    ]

    return all(test_cases)


@njit
def set_seed(seed: int):
    """Set the random seed for numba-compiled functions.

    Args:
        seed (int): Random seed value
    """
    np.random.seed(seed)
