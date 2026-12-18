from copy import deepcopy
from typing import Any, Callable, Optional

import h5py
import logging
import numpy as np
import pandas as pd

from macro_data import SyntheticFirms
from macro_data.readers.emission_fraction.emission_fraction_reader import EmissionFractions
from macro_data.readers.exo_prices import SectorExoPrices
from macromodel.agents.agent import Agent
from macromodel.agents.firms.firm_ts import FirmTimeSeries
from macromodel.agents.firms.func.productivity_investment_planner import (
    NoProductivityInvestmentPlanner,
)
from macromodel.agents.firms.utils.create_bundle_matrix import create_bundle_matrix
from macromodel.configurations import FirmsConfiguration
from macromodel.markets.credit_market.credit_market import CreditMarket
from macromodel.markets.goods_market.value_type import ValueType
from macromodel.util.function_mapping import functions_from_model, update_functions

from macromodel.timestep import Timestep
from macromodel.policy.personal_income_tax import PersonalIncomeTax

# Per-industry series written into the lightweight HDF5 for diagnostics
# (see :meth:`Firms.industry_timeseries_dataframes`).
_INDUSTRY_TS_SUM_FIELDS = (
    "production",
    # Emissions by industry and by fuel (tCO2e per period): the base of the OBPS charge
    # and the first thing to check when a sector's carbon cost looks wrong.
    "inputs_emissions",
    "inputs_emissions_ch4",
    "capital_emissions",
    "coal_inputs_emissions",
    "gas_inputs_emissions",
    "oil_inputs_emissions",
    "refined_products_inputs_emissions",
    "estimated_demand",
    "real_amount_sold",
    "inventory",
    "limiting_intermediate_inputs",
    # The capital-side constraint.  Without it the shallow summary cannot say whether a
    # supply-constrained run is short of intermediate inputs or of capital, which is the
    # first question to ask of any collapse; the full multi-GB save was previously the
    # only way to see it.
    "limiting_capital_inputs",
    # Wage decomposition.  The labour share is wages / value added, and wages are
    # employment x wage rate -- without both terms the shallow summary cannot say whether a
    # rising labour share comes from hiring or from a spiralling wage *rate*, which is the
    # first question to ask of any wage-driven collapse.
    "total_wage",
    "number_of_employees",
    # Value-added components. GVA by sector is nominal production less intermediate
    # consumption, and neither term was exported -- so the shallow summary could show a
    # sector's OUTPUT moving without saying whether the value it added moved with it.
    # Both are NOMINAL (they are cost/receipt aggregates), unlike `production`, which is
    # real; see the series_units table written alongside.
    "used_intermediate_inputs_costs",
    "taxes_paid_on_production",
)
_INDUSTRY_TS_WEIGHTED_FIELDS = {
    "price": "production",
    # Employment-weighted: these are per-worker/intensive quantities, so summing them
    # across firms would be meaningless.
    "real_wage_per_capita": "number_of_employees",
    "wage_tightness_markup": "number_of_employees",
    # The two productivity terms wages are indexed to.  set_employee_income multiplies
    # each stayer's wage by current/prev labour_productivity_factor, and set_offered_wage
    # multiplies by that ratio *and* the TFP multiplier -- so without these series the
    # shallow summary cannot say which productivity term (if either) is driving a wage
    # spiral, only that one is happening.
    "labour_productivity_factor": "number_of_employees",
    "labour_productivity": "number_of_employees",
}


def _weighted_effective_coefficient(
    base_coeff: float,
    multipliers: np.ndarray | None,
    firms_idx: np.ndarray,
    input_j: int,
    production: np.ndarray,
) -> float | None:
    """Production-weighted effective coefficient ``base * multiplier`` for one (industry, input).

    The effective intermediate/capital coefficient of a firm is
    ``base_coeff * multiplier[firm, input_j]``.  This collapses the firms of a
    single industry to one representative value, weighting by current
    production (falling back to a simple mean when production is all zero), so
    that overwriting the coefficient preserves total input use.  Returns
    ``None`` when there are no firms for the industry.
    """
    if firms_idx.size == 0:
        return None
    if multipliers is None:
        return float(base_coeff)
    mult = np.asarray(multipliers)[firms_idx, input_j].astype(float)
    weights = production[firms_idx].astype(float) if production is not None else None
    if weights is None or weights.sum() <= 0.0:
        mean_mult = float(np.mean(mult)) if mult.size else 1.0
    else:
        mean_mult = float(np.average(mult, weights=weights))
    return float(base_coeff) * mean_mult


def _intensity_target_productivity(
    baseline_eff: float,
    anchor_intensity: float,
    current_intensity: float,
) -> float | None:
    """Target productivity coefficient for the intensity-target linkage.

    Productivity is the reciprocal of energy-per-output, so a rise in CIMS
    intensity relative to the anchor year lowers productivity:

        target = baseline_eff * (anchor_intensity / current_intensity)

    Returns ``None`` (leave the coefficient unchanged) when any input is not a
    usable positive, finite number.
    """
    for v in (baseline_eff, anchor_intensity, current_intensity):
        if v is None or not np.isfinite(v) or v <= 0.0:
            return None
    return float(baseline_eff) * (float(anchor_intensity) / float(current_intensity))


class Firms(Agent):
    """A collection of producing firms in the economy.

    This class represents the productive sector of the economy, managing multiple firms
    that produce goods using labor, intermediate inputs, and capital inputs. Each firm:
    - Makes production decisions based on expected demand and capacity
    - Sets prices based on costs and market conditions
    - Hires workers and sets wages
    - Manages inventory and input stocks
    - Makes investment decisions
    - Handles financial decisions (borrowing, etc.)
    - Can become insolvent

    The firms operate in discrete time steps, with each period involving:
    1. Planning (production targets, input needs, hiring)
    2. Market participation (labor, credit, goods markets)
    3. Production and sales
    4. Financial settlement (wages, loans, taxes)

    Attributes:
        country_name (str): Country the firms operate in
        all_country_names (list[str]): All countries in simulation
        n_industries (int): Number of industry sectors
        functions (dict[str, Callable]): Production and decision functions
        ts (FirmTimeSeries): Time series data for firms
        states (dict[str, np.ndarray]): Current state variables
        base_intermediate_inputs_productivity_matrix (np.ndarray): Input-output coefficients
        base_capital_inputs_productivity_matrix (np.ndarray): Capital productivity coefficients
        base_capital_inputs_depreciation_matrix (np.ndarray): Capital depreciation rates
        goods_criticality_matrix (np.ndarray): Critical input requirements
        intermediate_inputs_utilisation_rate (float): Input capacity utilization
        capital_inputs_utilisation_rate (float): Capital capacity utilization
        capital_inputs_delay (np.ndarray): Investment implementation lags
        depreciation_rates (np.ndarray): Asset depreciation rates
        average_initial_price (np.ndarray): Initial price levels
        configuration (FirmsConfiguration): Model parameters
        industries (list[str]): Industry sector names
    """

    def __init__(
        self,
        country_name: str,
        all_country_names: list[str],
        n_industries: int,
        functions: dict[str, Callable],
        ts: FirmTimeSeries,
        states: dict[str, np.ndarray],
        intermediate_inputs_productivity_matrix: np.ndarray,
        capital_inputs_productivity_matrix: np.ndarray,
        capital_inputs_depreciation_matrix: np.ndarray,
        goods_criticality_matrix: np.ndarray,
        intermediate_inputs_utilisation_rate: float,
        capital_inputs_utilisation_rate: float,
        depreciation_rates: np.ndarray,
        capital_inputs_delay: np.ndarray,
        average_initial_price: np.ndarray,
        configuration: FirmsConfiguration,
        industries: list[str],
        bundle_matrix: np.ndarray,
        emission_fractions: Optional[EmissionFractions] = None,
    ):
        """Initialize the firms sector.

        Args:
            country_name (str): Country identifier
            all_country_names (list[str]): All countries in simulation
            n_industries (int): Number of industry sectors
            functions (dict[str, Callable]): Production and decision functions
            ts (FirmTimeSeries): Time series container
            states (dict[str, np.ndarray]): Initial state variables
            intermediate_inputs_productivity_matrix (np.ndarray): Input-output coefficients
            capital_inputs_productivity_matrix (np.ndarray): Capital productivity coefficients
            capital_inputs_depreciation_matrix (np.ndarray): Capital depreciation rates
            goods_criticality_matrix (np.ndarray): Critical input requirements
            intermediate_inputs_utilisation_rate (float): Input capacity utilization
            capital_inputs_utilisation_rate (float): Capital capacity utilization
            depreciation_rates (np.ndarray): Asset depreciation rates
            capital_inputs_delay (np.ndarray): Investment implementation lags
            average_initial_price (np.ndarray): Initial price levels
            configuration (FirmsConfiguration): Model parameters
            industries (list[str]): Industry sector names
            bundle_matrix (np.ndarray): Matrix to manage bundles for goods (mapping each industry to an
                                               identifier of similar goods for which it can be substituted)
            emission_fractions (Optional[EmissionFractions]): Per-industry emission fraction multipliers
        """
        n_transactors = ts.current("n_firms")
        super().__init__(
            country_name,
            all_country_names,
            n_industries,
            n_transactors,
            n_transactors,
            ts,
            states,
            transactor_settings={
                "Buyer Value Type": ValueType.REAL,
                "Seller Value Type": ValueType.REAL,
                "Buyer Priority": 1,
                "Seller Priority": 1,
            },
        )

        self.functions: dict[str, Any] = functions
        self.base_intermediate_inputs_productivity_matrix = intermediate_inputs_productivity_matrix
        self.base_capital_inputs_productivity_matrix = capital_inputs_productivity_matrix
        self.base_capital_inputs_depreciation_matrix = capital_inputs_depreciation_matrix
        self.goods_criticality_matrix = goods_criticality_matrix
        self.intermediate_inputs_utilisation_rate = intermediate_inputs_utilisation_rate
        self.capital_inputs_utilisation_rate = capital_inputs_utilisation_rate
        self.capital_inputs_delay = capital_inputs_delay
        self.depreciation_rates = depreciation_rates

        self.average_initial_price = average_initial_price

        self.configuration = configuration

        self.industries = industries

        self.substitution_bundles = bundle_matrix

        self.emission_fractions = emission_fractions

    def get_effective_intermediate_coefficients(self, apply_blend: bool = True) -> np.ndarray:
        """Get the effective intermediate input coefficients for each firm.

        Returns base coefficients adjusted by firm-specific technical multipliers.
        Shape: [n_industries, n_firms] (transposed for firm-wise operations)
        """
        # Base matrix is [n_industries, n_industries]
        # Select columns for each firm's industry
        base_coefficients = self.base_intermediate_inputs_productivity_matrix[:, self.states["Industry"]].T

        # Apply firm-specific multipliers if they exist
        multipliers = self.states.get("intermediate_tech_multipliers")
        if multipliers is not None:
            # Multipliers are [n_firms, n_industries]
            # Base coefficients are [n_firms, n_industries] after transpose
            # Element-wise multiply each firm's coefficients by their multipliers
            base_coefficients = base_coefficients * multipliers

        return self._apply_recipe_blend(base_coefficients) if apply_blend else base_coefficients

    def set_recipe_blend(self, blend: Optional[dict[int, tuple[float, np.ndarray]]]) -> None:
        """Blend firms' input recipes with an exogenous one (e.g. a programme's bill of materials).

        ``blend`` maps firm index -> (share, recipe): ``share`` of the firm's output is made
        with ``recipe`` (real input per real unit of output, one entry per good), the rest
        with its own coefficients, so its input requirement per unit of output becomes
        (1 - share) * own + share * recipe. Applied on top of the base matrix and the tech
        multipliers (so on top of whatever the linkage set). None or {} clears it.
        """
        self._recipe_blend = blend or None

    def _apply_recipe_blend(self, productivity: np.ndarray) -> np.ndarray:
        blend = getattr(self, "_recipe_blend", None)
        if not blend:
            return productivity
        out = np.array(productivity, dtype=float, copy=True)
        with np.errstate(divide="ignore"):
            for i, (share, recipe) in blend.items():
                own = 1.0 / out[i]  # productivity inf (unused input) -> 0 per unit output
                need = (1.0 - share) * own + share * np.asarray(recipe, dtype=float)
                out[i] = np.where(need > 0.0, 1.0 / need, np.inf)
        return out

    def get_effective_capital_coefficients(self) -> np.ndarray:
        """Get the effective capital input coefficients for each firm.

        Returns base coefficients adjusted by firm-specific technical multipliers.
        Shape: [n_industries, n_firms] (transposed for firm-wise operations)
        """
        # For capital, we use the depreciation matrix
        base_coefficients = self.base_capital_inputs_productivity_matrix[:, self.states["Industry"]].T

        # Apply firm-specific multipliers if they exist
        multipliers = self.states.get("capital_tech_multipliers")
        if multipliers is not None:
            return base_coefficients * multipliers

        return base_coefficients

    @classmethod
    def from_pickled_agent(
        cls,
        synthetic_firms: SyntheticFirms,
        configuration: FirmsConfiguration,
        country_name: str,
        all_country_names: list[str],
        goods_criticality_matrix: pd.DataFrame | np.ndarray,
        average_initial_price: np.ndarray,
        industries: list[str],
        add_emissions: bool = False,
        emission_fractions: Optional[EmissionFractions] = None,
        firm_exo_prices: Optional[SectorExoPrices] = None,
    ):
        """Create a Firms instance from pickled synthetic data.

        Factory method that constructs a Firms object from serialized synthetic data,
        configuration parameters, and initial economic conditions.

        Args:
            synthetic_firms (SyntheticFirms): Synthetic firm data
            configuration (FirmsConfiguration): Model configuration parameters
            country_name (str): Country identifier
            all_country_names (list[str]): All countries in simulation
            goods_criticality_matrix (pd.DataFrame | np.ndarray): Input criticality coefficients
            average_initial_price (np.ndarray): Initial price levels
            industries (list[str]): Industry sector names
            add_emissions (bool, optional): Whether to track emissions. Defaults to False.
            emission_fractions (Optional[EmissionFractions]): Per-industry emission fraction multipliers.

        Returns:
            Firms: Initialized Firms instance
        """
        from macromodel.agents.firms.func.prices import SectorExogenousPriceSetter

        functions = functions_from_model(model=configuration.functions, loc="macromodel.agents.firms")

        if isinstance(functions.get("prices"), SectorExogenousPriceSetter) and firm_exo_prices is not None:
            functions["prices"].firm_exo_prices = firm_exo_prices
            functions["prices"].overriden_industries = industries

        intermediate_inputs_productivity_matrix = synthetic_firms.intermediate_inputs_productivity_matrix
        capital_inputs_productivity_matrix = synthetic_firms.capital_inputs_productivity_matrix
        capital_inputs_depreciation_matrix = synthetic_firms.capital_inputs_depreciation_matrix
        if isinstance(goods_criticality_matrix, pd.DataFrame):
            goods_criticality_matrix = goods_criticality_matrix.values

        corr_employees = synthetic_firms.firm_data["Employees ID"]

        corr_employees = [[int(x) for x in sublist if not pd.isna(x)] for sublist in corr_employees]

        data = synthetic_firms.firm_data.drop(columns=["Employees ID"]).astype(float).rename_axis("Firm ID")

        if add_emissions:
            inputs_emissions = synthetic_firms.firm_data["Input Emissions"].values
            capital_emissions = synthetic_firms.firm_data["Capital Emissions"].values
            inputs_emissions_ch4 = np.zeros_like(inputs_emissions)
            capital_emissions_ch4 = np.zeros_like(capital_emissions)
            input_dict: dict = {
                f"{key}_inputs_emissions": synthetic_firms.firm_data[f"{emitting_industry} Input Emissions"]
                for key, emitting_industry in zip(
                    ["coal", "oil", "gas", "refined_products"], ["Coal", "Oil", "Gas", "Refined Products"]
                )
            }
            capital_dict = {
                f"{key}_capital_emissions": synthetic_firms.firm_data[f"{emitting_industry} Capital Emissions"]
                for key, emitting_industry in zip(
                    ["coal", "oil", "gas", "refined_products"], ["Coal", "Oil", "Gas", "Refined Products"]
                )
            }

        else:
            inputs_emissions = None
            capital_emissions = None
            inputs_emissions_ch4 = None
            capital_emissions_ch4 = None
            input_dict = {}
            capital_dict = {}

        ts = FirmTimeSeries.from_data(
            data=data,
            intermediate_inputs_stock=synthetic_firms.intermediate_inputs_stock,
            used_intermediate_inputs=synthetic_firms.used_intermediate_inputs,
            capital_inputs_stock=synthetic_firms.capital_inputs_stock,
            used_capital_inputs=synthetic_firms.used_capital_inputs,
            initial_good_prices=average_initial_price,
            n_industries=len(synthetic_firms.industries),
            calculate_hill_exponent=configuration.calculate_hill_exponent,
            inputs_emissions=inputs_emissions,
            capital_emissions=capital_emissions,
            inputs_emissions_ch4=inputs_emissions_ch4,
            capital_emissions_ch4=capital_emissions_ch4,
            **input_dict,
            **capital_dict,
        )

        states: dict[str, Any] = {}

        for state_name in [
            "Industry",
            "Corresponding Bank ID",
        ]:
            if state_name not in data.columns:
                raise ValueError("Missing " + state_name + " from the data for initialising firms.")
            states[state_name] = data[state_name].fillna(-1).values.astype(int)

        states["Employments"] = corr_employees
        states["is_insolvent"] = np.full(data.shape[0], False)
        states["Excess Demand"] = np.zeros(data.shape[0])

        states["Labour Productivity by Industry"] = synthetic_firms.labour_productivity_by_industry

        # Initialize TFP multiplier to 1.0 (no TFP effect initially)
        states["tfp_multiplier"] = np.ones(data.shape[0])

        # Initialize technical coefficient multipliers and cumulative improvements
        n_firms = data.shape[0]
        n_industries = len(synthetic_firms.industries)

        # Multipliers start at 1.0 (no improvement initially)
        states["intermediate_tech_multipliers"] = np.ones((n_firms, n_industries))
        states["capital_tech_multipliers"] = np.ones((n_firms, n_industries))

        # Cumulative improvements start at 0.0
        states["cumulative_intermediate_improvements"] = np.zeros((n_firms, n_industries))
        states["cumulative_capital_improvements"] = np.zeros((n_firms, n_industries))

        bundle_matrix = create_bundle_matrix(np.array(configuration.substitution_bundles))

        return cls(
            country_name,
            all_country_names,
            len(synthetic_firms.industries),
            functions,
            ts,
            states,
            intermediate_inputs_productivity_matrix,
            capital_inputs_productivity_matrix,
            capital_inputs_depreciation_matrix,
            goods_criticality_matrix,
            configuration.parameters.intermediate_inputs_utilisation_rate,
            configuration.parameters.capital_inputs_utilisation_rate,
            np.array(configuration.parameters.depreciation_rates),
            np.array(configuration.parameters.capital_inputs_delay),
            average_initial_price,
            configuration=configuration,
            industries=industries,
            bundle_matrix=bundle_matrix,
            emission_fractions=emission_fractions,
        )

    @property
    def industries_dataframe(self) -> pd.DataFrame:
        """Get a DataFrame mapping firms to their industries.

        Returns a DataFrame with firm indices and their corresponding industry names.

        Returns:
            pd.DataFrame: DataFrame with 'Firm_ID' as the index and 'Industry' as the column.
        """
        # Get the industry indices of the firms
        industry_indices = self.states["Industry"]

        # Map industry indices to industry names
        industry_names = [self.industries[i] for i in industry_indices]

        # Assuming firms are indexed from 0 to N-1
        firm_indices = np.arange(len(industry_indices))

        # Create the DataFrame
        df = pd.DataFrame({"Industry": industry_names}, index=firm_indices)
        df.index.name = "Firm_ID"

        return df

    def set_transmission_loss_rate(self, good_index: int, rate: float) -> None:
        """Gross up every BUYER's requirement for a good by its transmission loss rate.

        The model has no transmission losses: electricity production tracks electricity
        demand exactly, so it cannot reach CER's generation path, which exceeds CER's
        end-use demand by 13.8% (2020) to 17.4% (2035).

        The physically obvious representation -- the power sector consuming its own output
        -- does NOT work here. A self-input cannot bootstrap in a sequential model: firms
        must purchase inputs before producing, so D needs D that does not yet exist,
        production falls, less D exists, and it spirals. Measured: -100% production and
        43/43 sectors dead, with D->D use stuck at 4.2% instead of the intended 7%.

        Grossing up the buyers is equivalent in accounting -- generation = delivered /
        (1 - rate) either way -- with no circularity, and is arguably the better reading,
        since transmission loss is something the buyer pays for rather than something the
        generator consumes.

        Applied to EVERY buyer of the good, not only the linkage-owned pairs. Losses are a
        property of the grid, not of the CER scenario, so restricting them to the four
        linked sectors covered barely a fifth of electricity demand and lifted production
        by 0.5pp instead of the ~7pp intended. The producing sector itself is excluded --
        that is the self-input case, which cannot bootstrap in a sequential model.
        """
        if rate is None or not np.isfinite(rate) or not (0.0 < rate < 0.9):
            return
        j = int(good_index)
        factor = 1.0 / (1.0 - float(rate))
        base = self.base_intermediate_inputs_productivity_matrix
        # Every industry that actually uses this good: a finite, positive productivity
        # entry. inf marks "this industry does not use it".
        row = np.asarray(base[j], dtype=float)
        buyers = [
            i for i in range(base.shape[1])
            if i != j and np.isfinite(row[i]) and row[i] > 0.0
        ]
        if not buyers:
            return
        if not hasattr(self, "_loss_grossed_baseline"):
            self._loss_grossed_baseline: dict[tuple[int, int], float] = {}
        owned = getattr(self, "_linkage_owned_pairs", {}).get(
            "intermediate_tech_multipliers", set()
        )
        for i in buyers:
            key = (i, j)
            # Store the pre-loss coefficient so repeated milestone calls re-derive from it
            # rather than compounding the gross-up.
            #
            # For pairs the linkage OWNS, that store has to be refreshed every milestone.
            # This runs after `link()`, which rewrites those coefficients from the anchor
            # baseline each time, so a value cached at the first milestone is a STALE
            # pre-loss coefficient -- and writing `stale / factor` back silently discarded
            # every subsequent linkage update.  With `electricity_own_use` on, that froze
            # every buyer's electricity coefficient at its first-milestone value and
            # blocked electrification outright: row C20 realised 1-23% of the share change
            # the linkage had written for it (AB 0.07, ON 0.04, NS 0.01).  Unowned pairs
            # keep the cached value, because nothing rewrites them and re-deriving from
            # the live entry there really would compound the gross-up.
            if key not in self._loss_grossed_baseline or key in owned:
                self._loss_grossed_baseline[key] = float(base[j, i])
            productivity = self._loss_grossed_baseline[key]
            if np.isfinite(productivity) and productivity > 0.0:
                base[j, i] = productivity / factor

    def set_capital_intensity_uplift(self, industry_indices, factor: float | None) -> None:
        """Raise how much capital a sector needs per unit of output, by *factor*.

        THE POINT IS TO DECOUPLE INVESTMENT FROM THE PRODUCTION CEILING. The capacity
        floor is already an investment channel -- it raises the sector's capital TARGET,
        firms buy capital to reach it, and that is GFCF -- but the same capital also raises
        `limiting_capital_inputs`, which is stock x productivity, so a floor scaled up to
        represent higher investment silently licenses more OUTPUT too. For the power sector
        that is wrong twice over: sector D has no capacity-factor concept, so a ceiling set
        from capacity produces at capacity, and CER's generation is well below that.

        Measured on the 2050 Net-zero pair, scaling D's floor by the investment multiplier
        without this: provincial generation share-distance against CER 0.081 -> 0.176,
        Manitoba 1.14 -> 1.82, and total incremental investment FELL (+786bn -> +665bn)
        because the misallocated power capital crowded out better uses.

        Dividing capital productivity by the same factor the floor is multiplied by cancels
        on the ceiling (stock x productivity is unchanged) and compounds on investment. It
        is also the physically honest reading: net-zero generation needs more capital per
        MWh because wind and solar have low capacity factors, and "more capital per unit of
        output" IS a productivity reduction.

        NOT `transition_capital`, which lowers the same productivity but with NO matching
        floor -- that tells a sector its output got harder to produce and constrains it.
        Measured there, D's 2035 employment fell 12.2%. The pairing is what makes this
        expansionary rather than contractionary.

        The pre-uplift coefficient is cached per (capital good, sector) so repeated
        milestone calls re-derive from it rather than compounding, exactly as
        `set_transmission_loss_rate` does.

        Args:
            industry_indices: sectors whose capital requirement to raise; empty/None clears.
            factor: multiplier on capital needed per unit output; <= 1 is a no-op.
        """
        if not hasattr(self, "_capital_uplift_baseline"):
            self._capital_uplift_baseline: dict[tuple[int, int], float] = {}
        # Any positive factor, not just > 1. The composed factor is
        # `floor_index / target_ceiling_index`, and the investment multiplier is BELOW 1 in
        # seven of ten provinces (AB 0.835, ON 0.777, SK 0.812 ...), so a `> 1` guard drops
        # exactly the term that keeps their ceilings on CER's generation path -- measured,
        # it left them 15-20% under it. Below 1 means the sector needs LESS capital per unit
        # of output, which is the arithmetic consequence of a floor scaled down by that
        # multiplier; it is not a claim about technology.
        if not industry_indices or factor is None or not np.isfinite(factor) or factor <= 0.0:
            return
        if abs(factor - 1.0) < 1e-9:
            return
        base = self.base_capital_inputs_productivity_matrix
        # Pairs `link()` rewrites every milestone. Their cached pre-uplift value must be
        # REFRESHED, or the uplift re-derives from a stale coefficient and silently
        # discards everything link() has written since. Unowned pairs must keep the cached
        # value, because nothing rewrites them and re-reading the live entry there would
        # compound the uplift instead. This is the identical hazard, and identical fix, as
        # `set_transmission_loss_rate` -- which froze every buyer's electricity coefficient
        # at its first-milestone value before it was found.
        owned = getattr(self, "_linkage_owned_pairs", {}).get("capital_tech_multipliers", set())
        for i in industry_indices:
            i = int(i)
            if not (0 <= i < base.shape[1]):
                continue
            for j in range(base.shape[0]):
                coeff = float(base[j, i])
                # inf marks "this sector does not use this capital good"
                if not np.isfinite(coeff) or coeff <= 0.0:
                    continue
                key = (j, i)
                if key not in self._capital_uplift_baseline or (i, j) in owned:
                    self._capital_uplift_baseline[key] = coeff
                base[j, i] = self._capital_uplift_baseline[key] / float(factor)

    def set_capacity_floor(self, industry_indices, index: float | None) -> None:
        """Floor the reference capital stock of the given industries at ``initial * index``.

        Turns an exogenous capacity path (CER's installed-capacity dataset) into
        investment: the capital target rises, firms buy capital, and the capital ceiling
        on production rises with it.  A no-op when the configured target-capital function
        does not support it.

        Args:
            industry_indices: industries to floor; empty/None clears the floor.
            index: capacity index relative to initial capital stock.
        """
        fn = self.functions.get("target_capital_inputs")
        if fn is None or not hasattr(fn, "set_minimum_capital_stock"):
            return
        if not industry_indices or index is None:
            fn.set_minimum_capital_stock(None, None)
            return
        mask = np.isin(np.asarray(self.states["Industry"]), list(industry_indices))
        fn.set_minimum_capital_stock(mask, float(index))

    def set_capacity_ceiling(self, industry_indices, index: float | None) -> None:
        """Cap the reference capital stock of the given industries at ``initial * index``.

        The capacity floor's twin. The floor turns CER's capacity path into a LOWER
        bound on investment; nothing bounded it from above, so a slack province could
        over-build without limit -- Manitoba's D investment ran 3.3x by 2050 against a
        CER generation path of 1.27x, and the over-production fed the pool's
        slack-capture loop. A no-op when the configured target-capital function does
        not support it.
        """
        fn = self.functions.get("target_capital_inputs")
        if fn is None or not hasattr(fn, "set_maximum_capital_stock"):
            return
        if not industry_indices or index is None:
            fn.set_maximum_capital_stock(None, None)
            return
        mask = np.isin(np.asarray(self.states["Industry"]), list(industry_indices))
        fn.set_maximum_capital_stock(mask, float(index))

    def industry_timeseries_dataframes(self) -> dict[str, "pd.DataFrame"]:
        """Per-industry time series (timesteps x industries) for lightweight diagnostics.

        Aggregates the firm-level history to industry level so the shallow HDF5
        can carry a compact, lazily-sliceable per-sector view without a full
        (multi-GB) simulation save: quantity fields are summed across the firms
        in each industry; ``price`` is a production-weighted average.  Columns are
        industry codes.
        """
        industry = np.asarray(self.states["Industry"])
        n_ind = len(self.industries)

        def agg_sum(field: str) -> np.ndarray:
            hist = self.ts.historic(field)
            out = np.zeros((len(hist), n_ind))
            for t, arr in enumerate(hist):
                np.add.at(out[t], industry, np.asarray(arr, dtype=float).ravel())
            return out

        def agg_weighted(field: str, weight_field: str) -> np.ndarray:
            hist = self.ts.historic(field)
            whist = self.ts.historic(weight_field)
            steps = min(len(hist), len(whist))
            out = np.zeros((steps, n_ind))
            for t in range(steps):
                vals = np.asarray(hist[t], dtype=float).ravel()
                weights = np.asarray(whist[t], dtype=float).ravel()
                num = np.zeros(n_ind)
                den = np.zeros(n_ind)
                np.add.at(num, industry, vals * weights)
                np.add.at(den, industry, weights)
                out[t] = np.divide(num, den, out=np.zeros(n_ind), where=den > 0)
            return out

        cols = list(self.industries)
        frames: dict[str, pd.DataFrame] = {}
        for field in _INDUSTRY_TS_SUM_FIELDS:
            try:
                frames[field] = pd.DataFrame(agg_sum(field), columns=cols)
            except Exception as exc:  # noqa: BLE001 - one missing series must not drop the rest
                logging.warning("per-industry export: field %r skipped (%s: %s)", field, type(exc).__name__, exc)
        for field, weight_field in _INDUSTRY_TS_WEIGHTED_FIELDS.items():
            try:
                frames[field] = pd.DataFrame(agg_weighted(field, weight_field), columns=cols)
            except Exception as exc:  # noqa: BLE001
                logging.warning("per-industry export: field %r skipped (%s: %s)", field, type(exc).__name__, exc)

        # Gross value added, derived: nominal output less intermediate consumption.
        # Exported rather than left to the consumer because getting it wrong is easy --
        # `production` is REAL and `used_intermediate_inputs_costs` is NOMINAL, so the
        # two cannot be differenced without applying `price` first. That exact mixed-units
        # mistake has already cost this project one round of invalid analysis.
        try:
            prod = frames["production"].to_numpy()
            price = frames["price"].to_numpy()
            inter = frames["used_intermediate_inputs_costs"].to_numpy()
            steps = min(len(prod), len(price), len(inter))
            frames["gva_nominal"] = pd.DataFrame(
                prod[:steps] * price[:steps] - inter[:steps], columns=cols
            )
            frames["production_nominal"] = pd.DataFrame(
                prod[:steps] * price[:steps], columns=cols
            )
        except Exception:  # noqa: BLE001 - derived series must not break the export
            pass
        return frames

    def reset(self, configuration: FirmsConfiguration) -> None:
        """Reset the firms to initial state with new configuration.

        Resets all time series and state variables to initial values,
        updates function configurations, and recalculates initial stocks
        based on the new configuration parameters.

        Args:
            configuration (FirmsConfiguration): New model configuration
        """
        self.gen_reset()
        update_functions(model=configuration.functions, loc="macromodel.agents.firms", functions=self.functions)

        current_inv = (
            self.ts.current("production")
            * configuration.functions.target_production.parameters["target_inventory_to_production_fraction"]
        )

        industries = self.states["Industry"]
        initial_good_prices = self.average_initial_price

        inter_inputs_stock = (
            1.0
            / configuration.parameters.intermediate_inputs_utilisation_rate
            * np.divide(
                self.ts.current("production"),
                self.base_intermediate_inputs_productivity_matrix[:, industries],
                out=np.zeros(self.base_intermediate_inputs_productivity_matrix[:, industries].shape),
                where=self.base_intermediate_inputs_productivity_matrix[:, industries] != 0.0,
            ).T
        )

        cap_inputs_stock = (
            1.0
            / configuration.parameters.capital_inputs_utilisation_rate
            * np.divide(
                self.ts.current("production"),
                self.base_capital_inputs_productivity_matrix[:, industries],
                out=np.zeros(self.base_capital_inputs_productivity_matrix[:, industries].shape),
                where=self.base_capital_inputs_productivity_matrix[:, industries] != 0.0,
            ).T
        )

        self.ts.reset_values(  # noqa
            inventory=current_inv,
            initial_good_prices=initial_good_prices,
            intermediate_inputs_stock=inter_inputs_stock,
            capital_inputs_stock=cap_inputs_stock,
        )

        # Reset productivity multipliers to 1
        self.states["tfp_multiplier"] = np.ones_like(self.states["tfp_multiplier"])
        self.states["intermediate_tech_multipliers"] = np.ones_like(self.states["intermediate_tech_multipliers"])
        self.states["capital_tech_multipliers"] = np.ones_like(self.states["capital_tech_multipliers"])

        self.configuration = deepcopy(configuration)

    def update_number_of_firms(self) -> None:
        """Update the time series tracking number of firms.

        Records the current number of total firms and firms by industry
        in the time series data.
        """
        self.ts.n_firms.append(self.ts.current("n_firms"))
        self.ts.n_firms_by_industry.append(self.ts.current("n_firms_by_industry"))

    def set_estimates(
        self,
        current_estimated_growth: float,
        previous_average_good_prices: np.ndarray,
    ) -> None:
        """Set growth and demand estimates for firms.

        Updates time series with estimated growth rates by firm and
        estimated demand based on current economic conditions.

        Args:
            current_estimated_growth (float): Overall estimated growth rate
            previous_average_good_prices (np.ndarray): Previous period prices
        """
        self.ts.estimated_growth_by_firm.append(
            self.compute_estimated_growth_by_firm(previous_average_good_prices=previous_average_good_prices)
        )
        self.ts.estimated_demand.append(
            self.compute_estimated_demand(current_estimated_growth=current_estimated_growth)
        )

    def compute_estimated_growth_by_firm(
        self,
        previous_average_good_prices: np.ndarray,
        min_growth: float = -0.2,
        max_growth: float = 0.2,
    ) -> np.ndarray:
        """Calculate expected growth rates for each firm.

        Estimates firm-specific growth rates based on:
        - Price changes
        - Supply and demand conditions
        - Industry dynamics
        Growth rates are bounded between min_growth and max_growth.

        Args:
            previous_average_good_prices (np.ndarray): Previous period prices
            min_growth (float, optional): Minimum growth rate. Defaults to -0.2.
            max_growth (float, optional): Maximum growth rate. Defaults to 0.2.

        Returns:
            np.ndarray: Expected growth rate for each firm
        """
        if len(self.ts.historic("inventory")) == 1:
            prev_supply = self.ts.current("production") + self.ts.current("inventory")
        else:
            prev_supply = self.ts.current("production") + self.ts.prev("inventory")
        estimator = self.functions["growth_estimator"]
        extra = {}
        if float(getattr(estimator, "unit_cost_change_growth", 0.0) or 0.0) > 0.0:
            # OWN-COST-keyed growth rule (doc 5o): the firm's unit cost at the last completed
            # step deflated by the province's production-weighted price level (the sector
            # average prices weighted by each firm's production), so nominal inflation does
            # not read as a cost change.
            sectors = np.asarray(self.states["Industry"])
            prod = np.asarray(self.ts.current("production"), dtype=float)
            avg_by_firm = np.asarray(previous_average_good_prices, dtype=float)[sectors]
            level = float(np.average(avg_by_firm, weights=prod)) if prod.sum() > 0 else float(np.mean(avg_by_firm))
            if not np.isfinite(level) or level <= 0.0:
                level = 1.0
            extra["prev_real_unit_costs"] = np.asarray(self.ts.current("unit_costs"), dtype=float) / level
        growth = estimator.compute_growth(
            prev_average_good_prices=previous_average_good_prices,
            prev_firm_prices=self.ts.current("price"),
            prev_supply=prev_supply,
            prev_demand=self.ts.current("demand"),
            current_firm_sectors=self.states["Industry"],
            **extra,
        )
        return np.maximum(min_growth, np.minimum(max_growth, growth))

    def compute_estimated_demand(
        self,
        current_estimated_growth: float,
    ) -> np.ndarray:
        """Estimate future demand for each firm's output.

        Projects demand based on:
        - Previous period demand
        - Overall economic growth
        - Firm-specific growth expectations

        Args:
            current_estimated_growth (float): Overall estimated growth rate

        Returns:
            np.ndarray: Estimated demand for each firm
        """
        return self.functions["demand_estimator"].compute_estimated_demand(
            previous_demand=self.ts.current("demand"),
            current_estimated_growth=current_estimated_growth,
            estimated_growth_by_firm=self.ts.current("estimated_growth_by_firm"),
        )

    def set_targets(
        self,
        bank_overdraft_rate_on_firm_deposits: np.ndarray,
        estimated_growth: float,
        estimated_inflation: float,
        current_good_prices: np.ndarray,
    ) -> None:
        """Set production and input targets for firms.

        Updates time series with:
        - Input constraints (intermediate and capital)
        - Target production levels
        - Desired labor inputs
        - Target input purchases
        - Planned productivity investment

        Args:
            bank_overdraft_rate_on_firm_deposits (np.ndarray): Overdraft interest rates
            estimated_growth: Expected real growth rate
            estimated_inflation: Expected inflation rate
            current_good_prices (np.ndarray): Industry-level average prices
        """
        def _limit(coefficients):
            return self.functions["production"].compute_limiting_intermediate_inputs_stock(
                intermediate_inputs_productivity_matrix=coefficients,
                intermediate_inputs_stock=self.ts.current("intermediate_inputs_stock"),
                intermediate_inputs_utilisation_rate=self.intermediate_inputs_utilisation_rate,
                goods_criticality_matrix=self.goods_criticality_matrix,
                substitution_bundle_matrix=self.substitution_bundles,
            )

        limiting = _limit(self.get_effective_intermediate_coefficients())
        blend = getattr(self, "_recipe_blend", None)
        if blend:
            # A blended firm runs two lines: its own work (1 - share of output, own recipe)
            # and the programme (share, programme recipe). A shortage of programme inputs
            # can only hold back the programme line, never the firm's own work.
            own_limit = _limit(self.get_effective_intermediate_coefficients(apply_blend=False))
            for i, (share, _) in blend.items():
                limiting[i] = max(limiting[i], (1.0 - share) * own_limit[i])
        self.ts.limiting_intermediate_inputs.append(limiting)
        self.ts.limiting_capital_inputs.append(
            self.functions["production"].compute_limiting_capital_inputs_stock(
                capital_inputs_productivity_matrix=self._capital_coefficients_for_limit(),
                capital_inputs_stock=self.ts.current("capital_inputs_stock"),
                capital_inputs_utilisation_rate=self.capital_inputs_utilisation_rate,
                goods_criticality_matrix=self.goods_criticality_matrix,
                substitution_bundle_matrix=self.substitution_bundles,
            )
        )
        self.ts.target_production.append(
            self.compute_target_production(
                bank_overdraft_rate_on_firm_deposits=bank_overdraft_rate_on_firm_deposits,
            )
        )
        self.ts.desired_labour_inputs.append(self.compute_desired_labour_inputs())
        self.ts.target_intermediate_inputs_production.append(self.compute_target_intermediate_inputs_production())
        self.ts.target_capital_inputs_production.append(self.compute_target_capital_inputs_production())

        # Plan productivity investment using industry-level prices
        total_investment, tfp_investment, technical_investment = self.plan_productivity_investment(
            estimated_inflation=estimated_inflation,
            current_good_prices=current_good_prices,
        )
        # Store total investment for backward compatibility
        self.ts.planned_productivity_investment.append(total_investment)

        # Store separate components for new allocation logic (now done directly by the planner)
        self.ts.planned_tfp_investment.append(tfp_investment)
        self.ts.planned_technical_investment.append(technical_investment)

    def plan_productivity_investment(
        self,
        estimated_inflation: float,
        current_good_prices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Plan productivity investment amounts for each firm.

        Uses the productivity investment planner to determine optimal investment
        amounts based on current conditions and expected returns. Only invests
        if there is available cash after accounting for capital replacement needs.

        Args:
            estimated_inflation: Expected inflation rate
            current_good_prices: Industry-level average prices for inputs

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Total investment, TFP investment, technical investment
        """
        # Calculate expected capital costs using industry-level prices
        # Use current prices adjusted for inflation as expected prices
        expected_prices = (1 + estimated_inflation) * current_good_prices
        # Target capital inputs are in real units, so multiply by expected prices to get costs
        expected_capital_costs = np.matmul(self.ts.current("target_capital_inputs"), expected_prices)

        # Calculate available cash for productivity investment
        # First ensure capital replacement is covered, then use remaining capacity

        # Current liquid resources (deposits, can be negative for overdrafts)
        current_deposits = self.ts.current("deposits")

        # Total credit capacity (short-term + long-term)
        total_target_credit = self.ts.current("target_short_term_credit") + self.ts.current("target_long_term_credit")

        # Total financial capacity = deposits + available credit
        total_financial_capacity = current_deposits + total_target_credit

        # Available cash = total capacity minus capital replacement needs
        # This ensures capital replacement is prioritized
        available_cash = total_financial_capacity - expected_capital_costs

        # Only allow positive available cash (no borrowing beyond capacity)
        available_cash = np.maximum(0.0, available_cash)

        # Get investment allocation from planner
        total_investment, tfp_investment, technical_investment = self.functions[
            "productivity_investment_planner"
        ].plan_productivity_investment(
            current_tfp=self.states["tfp_multiplier"],
            current_production=self.ts.current("production"),
            current_unit_costs=self.compute_unit_costs(),
            available_cash=available_cash,
            current_prices=current_good_prices,
            n_industries=self.n_industries,
            input_usage=self.ts.current("used_intermediate_inputs"),
            current_tech_multipliers=self.states["intermediate_tech_multipliers"],
            substitution_bundle_matrix=self.substitution_bundles,
        )

        return total_investment, tfp_investment, technical_investment

    def compute_estimated_profits(self, estimated_growth: float, estimated_inflation: float) -> np.ndarray:
        """Estimate future profits for each firm.

        Uses the profit estimator function to project future profits based on
        current profits and expected economic conditions.

        Args:
            estimated_growth (float): Expected real growth rate
            estimated_inflation (float): Expected inflation rate

        Returns:
            np.ndarray: Estimated profits for each firm
        """
        return self.functions["profit_estimator"].compute_estimated_profits(
            current_profits=self.ts.current("profits"),
            estimated_growth=estimated_growth,
            estimated_inflation=estimated_inflation,
        )

    def compute_target_production(
        self,
        bank_overdraft_rate_on_firm_deposits: np.ndarray,
    ) -> np.ndarray:
        """Calculate production targets for each firm.

        Sets target production levels based on:
        - Estimated demand
        - Current inventory levels
        - Input constraints (labor, intermediate, capital)
        - Financial constraints (equity, debt capacity)

        Args:
            bank_overdraft_rate_on_firm_deposits (np.ndarray): Overdraft interest rates

        Returns:
            np.ndarray: Target production quantities for each firm
        """
        target = self.functions["target_production"].compute_target_production(
            current_estimated_demand=self.ts.current("estimated_demand"),
            initial_inventory=self.ts.initial("inventory"),
            previous_inventory=self.ts.current("inventory"),
            previous_production=self.ts.current("production"),
            current_target_production=self.ts.current("target_production"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            current_firm_equity=self.ts.current("equity"),
            current_firm_debt=self.ts.current("debt"),
            previous_loans_applied_for=self.ts.current("target_short_term_credit")
            + self.ts.current("target_long_term_credit"),
            current_firm_deposits=self.ts.current("deposits"),
            interest_on_overdraft_rates=-bank_overdraft_rate_on_firm_deposits[self.states["Corresponding Bank ID"]]
            * np.minimum(0.0, self.ts.current("deposits")),
            interest_paid_on_loans=self.ts.current("interest_paid_on_loans"),
        )
        return self._apply_production_gate(
            self._apply_production_floor(self._apply_production_target(target))
        )

    def set_production_floor(self, industry_indices, index: float | None) -> None:
        """Floor selected industries' target production at ``initial * index``.

        THE GATE'S MISSING TWIN, for utilisation drifting DOWN rather than up.  The
        gate (below) clips over-producers whose output-per-capital escapes upward
        (Manitoba); nothing handled a province whose demand expectations lag a fast
        external build-out, leaving capacity-floored capital idle -- measured for
        Alberta's D under Net-zero (2026-08-23): realised output reaches only 0.66 of
        CER's generation path by 2050 while its capital tracks CER capacity, EVEN
        THOUGH Alberta's electricity is the cheapest in the country (0.63 vs
        neighbours 1.5-2.3) -- its sellers are sold out at pool time because they
        produced to lagging expectations, and the marginal MWh is imported at 3x the
        price.  Lifting the TARGET to the external path adds supply into a market
        where the province is already price-competitive, so the market absorbs it by
        displacing imports rather than being force-fed.

        A LIFT, not an override: a target already above the floor is untouched, so
        this composes with set_production_target (applied before) and
        set_production_gate (applied after -- the gate wins where both bind).  Same
        per-firm accumulation semantics as the gate/target siblings; input and
        capital constraints still bind downstream, so an unreachable floor shows up
        as a gap, not a fabrication.
        """
        if not industry_indices or index is None:
            self._production_floor_by_firm = None
            return
        mask = np.isin(np.asarray(self.states["Industry"]), list(industry_indices))
        if getattr(self, "_production_floor_by_firm", None) is None or \
                self._production_floor_by_firm.shape[0] != mask.shape[0]:
            self._production_floor_by_firm = np.full(mask.shape[0], np.nan)
        self._production_floor_by_firm[mask] = float(index)

    def _apply_production_floor(self, target: np.ndarray) -> np.ndarray:
        """Lift the target for floored firms.  No-op if unset."""
        idx = getattr(self, "_production_floor_by_firm", None)
        if idx is None or idx.shape[0] != target.shape[0]:
            return target
        mask = np.isfinite(idx)
        if not mask.any():
            return target
        initial = np.asarray(self.ts.initial("production"), dtype=float).ravel()
        if initial.shape != target.shape:
            return target
        out = np.array(target, copy=True)
        out[mask] = np.maximum(out[mask], initial[mask] * idx[mask])
        return out

    def set_production_gate(self, industry_indices, index: float | None) -> None:
        """Cap selected industries' target production at ``initial * index``.

        THE CAPACITY GATE, and the missing physical constraint the 2026-08-11
        capacity-factor diagnosis named: the Leontief limiting-capital computation
        ignores `capital_inputs_utilisation_rate` and uses EFFECTIVE (drifting)
        coefficients, so technical investment quietly raises output-per-capital --
        measured at ~1.5x of base by 2035-45 for Manitoba's D under a binding capital
        ceiling, while every uncapped province held ~1.0. A capital-side bound cannot
        close that valve; a production-side gate can, and unlike the S7 tighter
        ceiling it cannot migrate the excess to the next-slackest province, because
        every gated province is capped at its own external path.

        A CLAMP, not an override: production below the gate is untouched, so this
        composes with (and is applied after) set_production_target. Same per-firm
        accumulation semantics as the floor/ceiling/target siblings.
        """
        if not industry_indices or index is None:
            self._production_gate_by_firm = None
            return
        mask = np.isin(np.asarray(self.states["Industry"]), list(industry_indices))
        if getattr(self, "_production_gate_by_firm", None) is None or \
                self._production_gate_by_firm.shape[0] != mask.shape[0]:
            self._production_gate_by_firm = np.full(mask.shape[0], np.nan)
        self._production_gate_by_firm[mask] = float(index)

    def _apply_production_gate(self, target: np.ndarray) -> np.ndarray:
        """Clamp the target for gated firms.  No-op if unset."""
        idx = getattr(self, "_production_gate_by_firm", None)
        if idx is None or idx.shape[0] != target.shape[0]:
            return target
        mask = np.isfinite(idx)
        if not mask.any():
            return target
        initial = np.asarray(self.ts.initial("production"), dtype=float).ravel()
        if initial.shape != target.shape:
            return target
        out = np.array(target, copy=True)
        out[mask] = np.minimum(out[mask], initial[mask] * idx[mask])
        return out

    def set_production_target(self, industry_indices, index: float | None) -> None:
        """Drive selected industries' target production to ``initial * index``.

        EXOGENOUS PRODUCTION PATH. Where a linkage supplies an external production
        trajectory -- CER's published oil, gas and coal output -- this replaces the firms'
        own demand-driven target for those industries. Those sectors become INPUTS to the
        run rather than results of it, which is the honest framing and should be stated
        wherever the numbers are used.

        Why this rather than demand-side control: an exogenous demand path is absorbed
        only partially, because firms produce to their own expected demand and expectations
        adapt to realised sales. Six demand-side attempts are recorded in
        docs/cer_macroabm/supply_side_linkage_design.md; the best moved gas from -14.1% to
        -2.1% against a target of +25.5%, with capital unconstrained and inputs slack. The
        sector does not expand to fill an order book it has not yet seen.

        It is applied to the TARGET, not
        to production itself, so the input and capital constraints still bind: if the
        sector physically cannot reach the path, production falls short and that shows up
        as a gap rather than being papered over.

        Args:
            industry_indices: industries to drive; empty/None clears.
            index: production index relative to each firm's INITIAL production.
        """
        # PER-FIRM array (NaN = not driven), so several industries can be driven to
        # DIFFERENT indices. A single mask plus a single scalar would let each call
        # overwrite the last -- the exact latent bug found in set_minimum_capital_stock,
        # where flooring two sectors silently kept only one.
        if not industry_indices or index is None:
            self._production_target_by_firm = None
            return
        mask = np.isin(np.asarray(self.states["Industry"]), list(industry_indices))
        if getattr(self, "_production_target_by_firm", None) is None or                 self._production_target_by_firm.shape[0] != mask.shape[0]:
            self._production_target_by_firm = np.full(mask.shape[0], np.nan)
        self._production_target_by_firm[mask] = float(index)

    def _apply_production_target(self, target: np.ndarray) -> np.ndarray:
        """Override the target for firms on an exogenous production path.  No-op if unset."""
        idx = getattr(self, "_production_target_by_firm", None)
        if idx is None or idx.shape[0] != target.shape[0]:
            return target
        mask = np.isfinite(idx)
        if not mask.any():
            return target
        initial = np.asarray(self.ts.initial("production"), dtype=float).ravel()
        if initial.shape != target.shape:
            return target
        out = np.array(target, copy=True)
        out[mask] = initial[mask] * idx[mask]
        return out

    def compute_target_intermediate_inputs_production(self) -> np.ndarray:
        """Calculate target intermediate input production levels.

        Determines constrained intermediate input targets based on:
        - Previous production
        - Target production
        - Input constraints (labor, intermediate, capital)
        - Financial constraints (equity, debt)

        Returns:
            np.ndarray: Target intermediate input production for each firm
        """

        target_intermediate_inputs = self.functions[
            "target_production"
        ].compute_constrained_intermediate_inputs_target_production(
            previous_production=self.ts.current("production"),
            current_target_production=self.ts.current("target_production"),
            current_limiting_labour_inputs=self.ts.current("labour_inputs"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            current_firm_equity=self.ts.current("equity"),
            current_firm_debt=self.ts.current("debt"),
            previous_loans_applied_for=self.ts.current("target_short_term_credit")
            + self.ts.current("target_long_term_credit"),
        )

        target_intermediate_inputs = fillna(target_intermediate_inputs)

        return target_intermediate_inputs

    def compute_target_capital_inputs_production(self) -> np.ndarray:
        """Calculate target capital input production levels.

        Determines constrained capital input targets based on:
        - Previous production
        - Target production
        - Input constraints (labor, intermediate, capital)
        - Financial constraints (equity, debt)

        Returns:
            np.ndarray: Target capital input production for each firm
        """

        target_capital_inputs = self.functions[
            "target_production"
        ].compute_constrained_capital_inputs_target_production(
            previous_production=self.ts.current("production"),
            current_target_production=self.ts.current("target_production"),
            current_limiting_labour_inputs=self.ts.current("labour_inputs"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            current_firm_equity=self.ts.current("equity"),
            current_firm_debt=self.ts.current("debt"),
            previous_loans_applied_for=self.ts.current("target_short_term_credit")
            + self.ts.current("target_long_term_credit"),
        )

        target_capital_inputs = fillna(target_capital_inputs)

        return target_capital_inputs

    def compute_desired_labour_inputs(self) -> np.ndarray:
        """Calculate desired labor inputs for production.

        Determines optimal labor requirements based on:
        - Target production levels
        - Intermediate input constraints
        - Capital input constraints

        Returns:
            np.ndarray: Desired labor inputs for each firm
        """
        return self.functions["desired_labour"].compute_desired_labour(
            current_target_production=self.ts.current("target_production"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
        )

    def compute_labour_inputs(self, corresponding_firm: np.ndarray, current_labour_inputs: np.ndarray) -> np.ndarray:
        """Calculate effective labor inputs for each firm.

        Computes actual labor inputs based on:
        - Employee assignments
        - Labor productivity factors
        - Industry-specific productivity

        Args:
            corresponding_firm (np.ndarray): Mapping of employees to firms
            current_labour_inputs (np.ndarray): Raw labor inputs per employee

        Returns:
            np.ndarray: Effective labor inputs per firm
        """
        labour_inputs_from_employees = np.bincount(
            corresponding_firm[corresponding_firm >= 0],
            weights=current_labour_inputs[corresponding_firm >= 0],
            minlength=self.ts.current("n_firms"),
        )
        industry_labour_productivity_by_firm = self.states["Labour Productivity by Industry"][self.states["Industry"]]

        # Compute labour productivity
        self.ts.labour_productivity_factor.append(
            self.functions["labour_productivity"].compute_labour_productivity_factor(
                current_target_production=self.ts.current("target_production"),
                current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
                current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
                labour_inputs_from_employees=labour_inputs_from_employees,
                industry_labour_productivity_by_firm=industry_labour_productivity_by_firm,
            )
        )
        self.ts.labour_productivity.append(
            self.ts.current("labour_productivity_factor") * industry_labour_productivity_by_firm
        )

        # Compute labour inputs
        self.ts.labour_inputs.append(self.ts.current("labour_productivity") * labour_inputs_from_employees)
        self.ts.normalised_labour_inputs.append(industry_labour_productivity_by_firm * labour_inputs_from_employees)

        return labour_inputs_from_employees

    def compute_n_employees(self, corresponding_firm: np.ndarray) -> np.ndarray:
        """Count number of employees per firm.

        Args:
            corresponding_firm (np.ndarray): Mapping of employees to firms

        Returns:
            np.ndarray: Number of employees for each firm
        """
        return np.bincount(
            corresponding_firm[corresponding_firm >= 0],
            minlength=self.ts.current("n_firms"),
        )

    def compute_production(self) -> np.ndarray:
        """Calculate actual production quantities.

        Determines production based on:
        - Target production levels
        - Labor input constraints (scaled by TFP)
        - Intermediate input constraints (scaled by TFP)
        - Capital input constraints (scaled by TFP)

        Returns:
            np.ndarray: Actual production quantity for each firm
        """
        return self.functions["production"].compute_production(
            desired_production=self.ts.current("target_production"),
            current_labour_inputs=self.ts.current("labour_inputs"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            tfp_multiplier=self.states.get("tfp_multiplier"),
        )

    def compute_total_sales(self) -> np.ndarray:
        """Calculate total sales revenue net of production taxes.

        Returns:
            np.ndarray: Net sales revenue for each firm
        """
        return self.ts.current("price") * self.ts.current("real_amount_sold") - self.ts.current("taxes_paid_on_production")

    def compute_wages_markup(self) -> np.ndarray:
        """Calculate wage markup based on labor market tightness.

        Computes markup factor based on:
        - Historical desired labor inputs
        - Historical realized labor inputs

        Returns:
            np.ndarray: Wage markup factor for each firm
        """
        return self.functions["wage_setter"].compute_wage_tightness_markup(
            historic_desired_labour_inputs=self.ts.historic("desired_labour_inputs"),
            historic_realised_labour_inputs=self.ts.historic("labour_inputs"),
        )

    def compute_offered_wage_function(
        self,
        corresponding_firm: np.ndarray,
        current_individual_labour_inputs: np.ndarray,
        previous_employee_income: np.ndarray,
        unemployment_benefits_by_individual: float,
        income_taxes: float,
        employee_social_insurance_tax: float,
        employer_social_insurance_tax: float,
    ) -> Callable[[int, float | np.ndarray], float | np.ndarray]:
        """Create function that computes offered wages.

        Returns a function that calculates wage offers based on:
        - Employee productivity
        - Previous wages
        - Labor market conditions
        - Tax rates
        - Unemployment benefits

        Args:
            corresponding_firm (np.ndarray): Mapping of employees to firms
            current_individual_labour_inputs (np.ndarray): Current labor inputs
            previous_employee_income (np.ndarray): Previous wages
            unemployment_benefits_by_individual (float): Unemployment benefit rate
            income_taxes (float): Income tax rate
            employee_social_insurance_tax (float): Employee SI tax rate
            employer_social_insurance_tax (float): Employer SI tax rate

        Returns:
            np.ndarray: Wage offers for each firm
        """
        return self.functions["wage_setter"].get_offered_wage_given_labour_inputs_function(
            corresponding_firm=corresponding_firm,
            current_individual_labour_inputs=current_individual_labour_inputs,
            previous_employee_income=previous_employee_income,
            current_target_production=self.ts.current("target_production"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            industry_labour_productivity_by_firm=self.states["Labour Productivity by Industry"][
                self.states["Industry"]
            ],
            initial_wage_per_capita=self.ts.initial("real_wage_per_capita"),
            current_wage_per_capita=self.ts.current("real_wage_per_capita"),
            current_labour_productivity_factor=self.ts.current("labour_productivity_factor"),
            prev_labour_productivity_factor=self.ts.prev("labour_productivity_factor"),
            current_wage_tightness_markup=self.ts.current("wage_tightness_markup"),
            income_taxes=income_taxes,
            employee_social_insurance_tax=employee_social_insurance_tax,
            employer_social_insurance_tax=employer_social_insurance_tax,
            unemployment_benefits_by_individual=unemployment_benefits_by_individual,
            current_tfp_multiplier=self.states["tfp_multiplier"],
        )

    def set_employee_income(
        self,
        corresponding_firm: np.ndarray,
        current_individual_labour_inputs: np.ndarray,
        current_individual_stating_new_job: np.ndarray,
        current_employee_income: np.ndarray,
        current_individual_offered_wage: np.ndarray,
        labour_inputs_from_employees: np.ndarray,
        estimated_ppi_inflation: float,
        income_taxes: float,
        employee_social_insurance_tax: float,
        employer_social_insurance_tax: float,
        use_extended_PIT: bool,
        personal_income_tax_policy: PersonalIncomeTax,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Set employee wages based on offers and market conditions.

        Updates wages considering:
        - New vs existing employees
        - Offered wages
        - Expected inflation
        - Tax rates
        - Labor productivity

        Args:
            corresponding_firm (np.ndarray): Mapping of employees to firms
            current_individual_labour_inputs (np.ndarray): Labor inputs
            current_individual_stating_new_job (np.ndarray): New job indicators
            current_employee_income (np.ndarray): Current wages
            current_individual_offered_wage (np.ndarray): Wage offers
            labour_inputs_from_employees (np.ndarray): Labor inputs by firm
            estimated_ppi_inflation (float): Expected inflation
            income_taxes (float): Income tax rate
            employee_social_insurance_tax (float): Employee SI tax rate
            employer_social_insurance_tax (float): Employer SI tax rate
            use_extended_PIT (bool): Toggle for new personal income tax feature
            personal_income_tax_policy (PersonalIncomeTax): Personal income tax policy

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: 
                Updated employee incomes adjusted for all factors (net employ income), 
                gross employee income, 
                tax difference
        """
        return self.functions["wage_setter"].set_employee_income(
            corresponding_firm=corresponding_firm,
            current_individual_labour_inputs=current_individual_labour_inputs,
            current_individual_stating_new_job=current_individual_stating_new_job,
            current_employee_income=current_employee_income,
            current_individual_offered_wage=current_individual_offered_wage,
            current_target_production=self.ts.current("target_production"),
            current_limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            current_limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            labour_inputs_from_employees=labour_inputs_from_employees,
            industry_labour_productivity_by_firm=self.states["Labour Productivity by Industry"][
                self.states["Industry"]
            ],
            initial_wage_per_capita=self.ts.initial("real_wage_per_capita"),
            current_wage_per_capita=self.ts.current("real_wage_per_capita"),
            current_labour_productivity_factor=self.ts.current("labour_productivity_factor"),
            prev_labour_productivity_factor=self.ts.prev("labour_productivity_factor"),
            current_wage_tightness_markup=self.ts.current("wage_tightness_markup"),
            estimated_ppi_inflation=estimated_ppi_inflation,
            income_taxes=income_taxes,
            employee_social_insurance_tax=employee_social_insurance_tax,
            employer_social_insurance_tax=employer_social_insurance_tax,
            current_tfp_multiplier=self.states["tfp_multiplier"],
            use_extended_PIT=use_extended_PIT,
            personal_income_tax_policy=personal_income_tax_policy,
        )

    def update_total_wages_paid(
        self,
        corresponding_firm: np.ndarray,
        individual_wages: np.ndarray,
        income_taxes: float,
        employee_social_insurance_tax: float,
        employer_social_insurance_tax: float,
        cpi: float,
        use_extended_PIT: bool,
        individuals_personal_income_tax_paid: np.ndarray,
        individuals_personal_income_tax_adjustment: np.ndarray,
    ) -> None:
        """Update total wage payments including taxes and adjustments.

        Calculates total wage costs including:
        - Base wages
        - Employer social insurance contributions
        - Tax adjustments
        - Real wage per capita

        Args:
            corresponding_firm (np.ndarray): Mapping of employees to firms
            individual_wages (np.ndarray): Individual wage rates
            income_taxes (float): Income tax rate
            employee_social_insurance_tax (float): Employee SI tax rate
            employer_social_insurance_tax (float): Employer SI tax rate
            cpi (float): Consumer price index
            use_extended_PIT (bool): Toggle for new personal income tax feature
            individuals_personal_income_tax_paid (np.ndarray): Amount individuals paid for personal income tax
            individuals_personal_income_tax_adjustment (np.ndarray): Amount that reconciles amount 
                paid for personal income tax with amount owed
        """
        debug = False   # Diagnostics
        
        if use_extended_PIT:   # Use new tax pipeline (pre-tax wage)
            individual_wages_reconciled = individual_wages - individuals_personal_income_tax_adjustment
            real_wages = np.bincount(
                corresponding_firm[corresponding_firm >= 0],
                weights=individual_wages_reconciled[corresponding_firm >= 0],
                minlength=self.ts.current("n_firms"),
            )

            individuals_personal_income_tax_paid_reconciled = (
                individuals_personal_income_tax_paid 
                + individuals_personal_income_tax_adjustment
            )
            firm_personal_income_tax = np.bincount(
                corresponding_firm[corresponding_firm >= 0],
                weights=individuals_personal_income_tax_paid_reconciled[corresponding_firm >= 0],
                minlength=self.ts.current("n_firms"),
            )

            final_wages = cpi * (real_wages + firm_personal_income_tax)
        else:                       # Use original tax pipeline (post-tax wage)
            real_wages = np.bincount(
                corresponding_firm[corresponding_firm >= 0],
                weights=individual_wages[corresponding_firm >= 0],
                minlength=self.ts.current("n_firms"),
            )

            tax = (
                (1.0 + employer_social_insurance_tax)
                / (1 - employee_social_insurance_tax - income_taxes * (1 - employee_social_insurance_tax))
            )
            
            final_wages = cpi * real_wages * tax

        # Diagnostics
        if debug and use_extended_PIT:
            import math

            # Test equality of total income tax due and the assignment to individual firms  
            a = np.sum(firm_personal_income_tax)
            b = np.sum(individuals_personal_income_tax_paid_reconciled[corresponding_firm >= 0])
            # NOTE: only considers individuals assigned to firms
            print(f"Is the total income tax due from both methods close: {math.isclose(a, b)}")

        self.ts.total_wage.append(final_wages)
        self.ts.real_wage_per_capita.append(
            self.ts.current("total_wage") / cpi / self.ts.current("number_of_employees")
        )

    def compute_price(
        self,
        current_estimated_ppi_inflation: np.ndarray,
        previous_average_good_prices: np.ndarray,
        ppi_during: np.ndarray,
        extra_marginal_taxes: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Set prices for each firm's output.

        Determines prices based on:
        - Previous prices
        - Expected inflation
        - Market conditions (excess demand)
        - Inventory levels
        - Production costs
        - Industry dynamics

        Args:
            current_estimated_ppi_inflation (np.ndarray): Expected PPI inflation
            previous_average_good_prices (np.ndarray): Previous period prices
            ppi_during (np.ndarray): Producer price indices

        Returns:
            np.ndarray: New prices for each firm
        """
        return self.functions["prices"].compute_price(
            prev_prices=self.ts.current("price"),
            current_estimated_ppi_inflation=current_estimated_ppi_inflation,
            excess_demand=self.states["Excess Demand"],
            inventories=self.ts.current("inventory"),
            production=self.ts.current("production"),
            prev_average_good_prices=previous_average_good_prices,
            prev_firm_prices=self.ts.current("price"),
            prev_supply=(
                self.ts.current("production") + self.ts.current("inventory")
                if len(self.ts.historic("price")) == 1
                else self.ts.prev("production") + self.ts.current("inventory")
            ),
            prev_demand=self.ts.current("demand"),
            current_firm_sectors=self.states["Industry"],
            curr_unit_costs=self.ts.current("unit_costs"),
            prev_unit_costs=(
                self.ts.current("unit_costs") if len(self.ts.historic("price")) == 1 else self.ts.prev("unit_costs")
            ),
            ppi_during=ppi_during,
            current_time=len(self.ts.historic("price")),
            extra_marginal_taxes=extra_marginal_taxes,
        )

    def compute_unconstrained_demand_for_intermediate_inputs(
        self, good_prices: np.ndarray, extra_taxes: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Calculate unconstrained demand for intermediate inputs.

        Determines optimal intermediate input requirements without
        considering financial or supply constraints, based on:
        - Target production
        - Input-output coefficients
        - Current stocks
        - Production history

        Args:
            good_prices (np.ndarray): Current prices for inputs
            extra_taxes (np.ndarray, optional): Additional taxes on inputs. Defaults to None.

        Returns:
            np.ndarray: Unconstrained intermediate input demand for each firm
        """
        return self.functions["target_intermediate_inputs"].compute_unconstrained_target_intermediate_inputs(
            current_target_production=self.ts.current("target_intermediate_inputs_production"),
            intermediate_inputs_productivity_matrix=self.get_effective_intermediate_coefficients(),
            prev_intermediate_inputs_stock=self.ts.current("intermediate_inputs_stock"),
            initial_intermediate_inputs_stock=self.ts.initial("intermediate_inputs_stock"),
            prev_production=self.ts.current("production"),
            initial_production=self.ts.initial("production"),
            previous_good_prices=good_prices,
            substitution_bundle_matrix=self.substitution_bundles,
            extra_taxes=extra_taxes,
        )

    def compute_unconstrained_demand_for_intermediate_inputs_value(
            self, 
            current_good_prices: np.ndarray,
        ) -> np.ndarray:
        """Calculate value of unconstrained intermediate input demand.

        Computes the monetary value of desired intermediate inputs
        using current market prices.

        Args:
            current_good_prices (np.ndarray): Current prices for inputs

        Returns:
            np.ndarray: Value of unconstrained intermediate input demand for each firm
        """
        return np.matmul(
            self.ts.current("unconstrained_target_intermediate_inputs"),
            (current_good_prices),
        )

    def compute_unconstrained_demand_for_capital_inputs(
        self, good_prices: np.ndarray, extra_taxes: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Calculate unconstrained demand for capital inputs.

        Determines optimal capital input requirements without
        considering financial or supply constraints, based on:
        - Target production
        - Capital productivity coefficients
        - Current capital stock
        - Production history

        Args:
            good_prices: np.ndarray
            extra_taxes (np.ndarray, optional): Additional taxes on inputs. Defaults to None.

        Returns:
            np.ndarray: Unconstrained capital input demand for each firm
        """
        return self.functions["target_capital_inputs"].compute_unconstrained_target_capital_inputs(
            current_target_production=self.ts.current("target_capital_inputs_production"),
            capital_inputs_depreciation_matrix=self.base_capital_inputs_depreciation_matrix[
                :, self.states["Industry"]
            ].T,
            prev_capital_inputs_stock=self.ts.current("capital_inputs_stock"),
            initial_capital_inputs_stock=self.ts.initial("capital_inputs_stock"),
            prev_production=self.ts.current("production"),
            initial_production=self.ts.initial("production"),
            substitution_bundle_matrix=self.substitution_bundles,
            previous_good_prices=good_prices,
            extra_taxes=extra_taxes,
            # Unclamped, demand-driven production target. Used only by the
            # reference-capital-stock rule when forward_looking_reference_fraction > 0;
            # ignored at the default of 0.0.
            unconstrained_target_production=self.ts.current("target_production"),
        )

    def compute_unconstrained_demand_for_capital_inputs_value(
            self, 
            current_good_prices: np.ndarray,
        ) -> np.ndarray:
        """
        Calculate value of unconstrained capital input demand.
        
        Args:
            current_good_prices:

        Returns:
            np.ndarray: Value of unconstrained capital input demand for each firm
        """
        return np.matmul(
            self.ts.current("unconstrained_target_capital_inputs"),
            (current_good_prices),
        )

    def compute_target_credit(
            self, 
            estimated_growth: float, 
            estimated_inflation: float,
        ) -> None:
        """Calculate target borrowing levels for each firm.

        Determines desired short-term and long-term credit based on:
        - Expected growth and inflation
        - Projected cash flows
        - Input purchase needs
        - Investment plans

        Args:
            estimated_growth (float): Expected real growth rate
            estimated_inflation (float): Expected inflation rate
        """       
        estimated_corporate_taxes = (
            (1 + estimated_growth) * (1 + estimated_inflation) * self.ts.current("corporate_taxes_paid")
        )
        
        estimated_change_in_deposits = (
            self.ts.current("price") * self.ts.current("production")
            - self.ts.current("total_wage")
            - self.ts.current("labour_costs")
            - self.ts.current("taxes_paid_on_production")
            - estimated_corporate_taxes
            - self.ts.current("interest_paid")
            - self.ts.current("debt_installments")
        )
        estimated_deposits = self.ts.current("deposits") + estimated_change_in_deposits
        target_short_term_credit, target_long_term_credit = self.functions["target_credit"].compute_target_credit(
            estimated_deposits=estimated_deposits,
            unconstrained_target_intermediate_inputs_costs=self.ts.current(
                "unconstrained_target_intermediate_inputs_costs"
            ),
            unconstrained_target_capital_inputs_costs=self.ts.current("unconstrained_target_capital_inputs_costs"),
        )
        self.ts.target_short_term_credit.append(target_short_term_credit)
        self.ts.total_target_short_term_credit.append([target_short_term_credit.sum()])
        self.ts.target_long_term_credit.append(target_long_term_credit)
        self.ts.total_target_long_term_credit.append([target_long_term_credit.sum()])

    def compute_debt(self) -> np.ndarray:
        return self.ts.current("short_term_loan_debt") + self.ts.current("long_term_loan_debt")

    def compute_interest_paid_on_deposits(
        self,
        bank_interest_rate_on_firm_deposits: np.ndarray,
        bank_overdraft_rate_on_firm_deposits: np.ndarray,
    ) -> np.ndarray:
        return -(
            bank_interest_rate_on_firm_deposits[self.states["Corresponding Bank ID"]]
            * np.maximum(0.0, self.ts.current("deposits"))
            + bank_overdraft_rate_on_firm_deposits[self.states["Corresponding Bank ID"]]
            * np.minimum(0.0, self.ts.current("deposits"))
        )

    def compute_interest_paid(self) -> np.ndarray:
        """Calculate total interest payments.

        Sums interest paid on:
        - Loans
        - Deposits/overdrafts

        Returns:
            np.ndarray: Total interest paid by each firm
        """
        return self.ts.current("interest_paid_on_loans") + self.ts.current("interest_paid_on_deposits")

    def compute_offered_price(self) -> np.ndarray:
        """Calculate offered prices by industry.

        Computes weighted average prices based on:
        - Current prices
        - Production quantities
        - Inventory levels

        Returns:
            np.ndarray: Average offered price by industry
        """
        nom = np.bincount(
            self.states["Industry"],
            weights=self.ts.current("price_in_usd") * (self.ts.current("production") + self.ts.current("inventory")),
            minlength=self.n_industries,
        )
        real = np.bincount(
            self.states["Industry"],
            weights=self.ts.current("production") + self.ts.current("inventory"),
            minlength=self.n_industries,
        )
        avg_price = np.divide(nom, real, out=np.zeros(nom.shape), where=real != 0.0)
        avg_price[avg_price == 0.0] = self.ts.current("price_offered")[avg_price == 0.0]
        assert np.all(avg_price > 0.0)
        return avg_price

    def compute_maximum_excess_demand(self) -> np.ndarray:
        """Calculate maximum potential excess demand.

        Determines maximum additional demand that could be met based on:
        - Current production
        - Target production
        - Input constraints

        Returns:
            np.ndarray: Maximum excess demand for each firm
        """
        return self.functions["excess_demand"].set_maximum_excess_demand(
            current_production=self.ts.current("production"),
            target_production=self.ts.current("target_production"),
            limiting_intermediate_inputs=self.ts.current("limiting_intermediate_inputs"),
            limiting_capital_inputs=self.ts.current("limiting_capital_inputs"),
            limiting_labour_inputs=self.ts.current("labour_inputs"),
        )

    def prepare_buying_goods(
        self,
        previous_good_prices: np.ndarray,
        expected_inflation: float,
        assume_zero_growth: bool = False,
        extra_marginal_taxes: Optional[np.ndarray] = None,
    ) -> None:
        """Prepare firms' buying plans for goods market.

        Sets targets for:
        - Intermediate input purchases
        - Capital input purchases
        Considers:
        - Previous prices
        - Expected inflation
        - Growth assumptions

        Args:
            previous_good_prices (np.ndarray): Previous period prices
            expected_inflation (float): Expected inflation rate
            assume_zero_growth (bool, optional): Whether to assume no growth. Defaults to False.
        """
        # Firms evaluate affordability at the price they will actually pay, so a
        # marginal tax (e.g. OBPS) tightens the budget for the same real basket.
        _emt = (
            np.zeros_like(previous_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        _taxed_prices = previous_good_prices + _emt
        # Target intermediate inputs
        if assume_zero_growth:
            self.ts.target_intermediate_inputs.append(self.ts.initial("target_intermediate_inputs"))
        else:
            self.ts.target_intermediate_inputs.append(
                self.functions["target_intermediate_inputs"].compute_target_intermediate_inputs(
                    unconstrained_target_intermediate_inputs=self.ts.current(
                        "unconstrained_target_intermediate_inputs"
                    ),
                    target_short_term_credit=self.ts.current("target_short_term_credit"),
                    received_short_term_credit=self.ts.current("received_short_term_credit"),
                    previous_good_prices=_taxed_prices,
                    expected_inflation=expected_inflation,
                )
            )

        # Target capital inputs
        if assume_zero_growth:
            self.ts.target_capital_inputs.append(self.ts.initial("target_capital_inputs"))
        else:
            self.ts.target_capital_inputs.append(
                self.functions["target_capital_inputs"].compute_target_capital_inputs(
                    unconstrained_target_capital_inputs=self.ts.current("unconstrained_target_capital_inputs"),
                    target_long_term_credit=self.ts.current("target_long_term_credit"),
                    received_long_term_credit=self.ts.current("received_long_term_credit"),
                    previous_good_prices=_taxed_prices,
                    expected_inflation=expected_inflation,
                )
            )

        # Setting total real amount of goods to buy (+ any exogenous programme orders the
        # firms pay for themselves, see set_exogenous_capital_orders)
        exo = getattr(self, "_exo_capital_orders", None)
        base_buy = self.ts.current("target_intermediate_inputs") + self.ts.current("target_capital_inputs")
        self.set_goods_to_buy(base_buy if exo is None else base_buy + exo)

    def prepare_selling_goods(self) -> None:
        """Prepare firms' selling plans for goods market.

        Sets up:
        - Quantities to sell (production + inventory)
        - Prices in USD
        - Industry classifications
        - Maximum excess demand
        """
        self.set_goods_to_sell(self.ts.current("production") + self.ts.current("inventory"))
        self.ts.price_in_usd.append(1.0 / self.exchange_rate_usd_to_lcu * self.ts.current("price"))
        self.ts.price_offered.append(self.compute_offered_price())
        self.set_prices(self.ts.current("price_in_usd"))
        self.set_seller_industries(self.states["Industry"])
        self.set_maximum_excess_demand(self.compute_maximum_excess_demand())

    def prepare_goods_market_clearing(
        self,
        exchange_rate_usd_to_lcu: float,
        previous_good_prices: np.ndarray,
        expected_inflation: float,
        extra_marginal_taxes: Optional[np.ndarray] = None,
    ) -> None:
        """Prepare all aspects of goods market participation.

        Coordinates:
        - Exchange rate setting
        - Buying plans
        - Selling plans

        Args:
            exchange_rate_usd_to_lcu (float): Exchange rate USD to local currency
            previous_good_prices (np.ndarray): Previous period prices
            expected_inflation (float): Expected inflation rate
        """
        self.set_exchange_rate(exchange_rate_usd_to_lcu)
        self.prepare_buying_goods(
            previous_good_prices=previous_good_prices,
            extra_marginal_taxes=extra_marginal_taxes,
            expected_inflation=expected_inflation,
        )
        self.prepare_selling_goods()

    def set_exogenous_capital_orders(self, orders_real) -> None:
        """Exogenous programme orders (real units, firms x goods) the firms pay for themselves.

        Added to this quarter's purchases and paid like any purchase (deposits, overdraft).
        What arrives is kept OUT of productive capital and intermediate stocks -- a building
        retrofit replaces equipment, it does not expand capacity -- but counted in GFCF.
        ``None`` clears it.
        """
        self._exo_capital_orders = None if orders_real is None else np.asarray(orders_real, dtype=float)

    def distribute_bought_goods(self) -> None:
        """Distribute purchased goods between intermediate and capital inputs.

        Allocates actual purchases based on:
        - Desired intermediate inputs
        - Desired investment
        - Actual quantities bought
        """
        buy_real = self.ts.current("real_amount_bought")
        exo = getattr(self, "_exo_capital_orders", None)
        self._exo_received = None
        if exo is not None:
            wanted = (self.ts.current("target_intermediate_inputs")
                      + self.ts.current("target_capital_inputs") + exo)
            share = np.divide(exo, wanted, out=np.zeros_like(exo), where=wanted > 0)
            self._exo_received = buy_real * share
            buy_real = buy_real - self._exo_received
        (
            new_intermediate_inputs,
            new_capital_inputs,
        ) = self.functions["bought_goods_distributor"].distribute_bought_goods(
            desired_intermediate_inputs=self.ts.current("target_intermediate_inputs"),
            desired_investment=self.ts.current("target_capital_inputs"),
            buy_real=buy_real,
        )
        self.ts.real_amount_bought_as_intermediate_inputs.append(new_intermediate_inputs)
        self.ts.real_amount_bought_as_capital_goods.append(new_capital_inputs)
        """
        print(
            "DBG",
            list(
                (
                    (self.ts.current("target_intermediate_inputs") - new_intermediate_inputs).sum(axis=0)
                    + (self.ts.current("target_capital_inputs") - new_capital_inputs).sum(axis=0)
                ).round(2)
            ),
        )
        """

    def compute_gross_fixed_capital_formation(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate gross fixed capital formation.

        Computes value of capital goods purchases at current prices.

        Args:
            current_good_prices (np.ndarray): Current prices for valuation

        Returns:
            np.ndarray: Value of capital formation by industry
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        gfcf = (self.ts.current("real_amount_bought_as_capital_goods") * (current_good_prices + _emt)).sum(axis=0)
        exo = getattr(self, "_exo_received", None)
        if exo is not None:
            gfcf = gfcf + (exo * (current_good_prices + _emt)).sum(axis=0)
        return gfcf

    def update_total_newly_bought_costs(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> None:
        """Update costs of newly purchased inputs.

        Allocates purchase costs between:
        - Intermediate inputs
        - Capital inputs
        Based on relative quantities at current prices.

        Args:
            current_good_prices (np.ndarray): Current prices for valuation
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        amount_ii = (self.ts.current("real_amount_bought_as_intermediate_inputs") * (current_good_prices + _emt)).sum(axis=1)
        amount_cap = (self.ts.current("real_amount_bought_as_capital_goods") * (current_good_prices + _emt)).sum(axis=1)

        # Just take fractions
        self.ts.total_intermediate_inputs_bought_costs.append(
            self.ts.current("nominal_amount_spent_in_lcu").sum(axis=1)
            * np.divide(
                amount_ii,
                amount_ii + amount_cap,
                out=np.zeros(amount_ii.shape),
                where=amount_ii + amount_cap != 0,
            )
        )
        self.ts.total_capital_inputs_bought_costs.append(
            self.ts.current("nominal_amount_spent_in_lcu").sum(axis=1)
            - self.ts.current("total_intermediate_inputs_bought_costs")
        )

    def compute_demand(self) -> np.ndarray:
        """Calculate realized demand for each firm's output.

        Combines:
        - Actual sales
        - Excess demand

        Returns:
            np.ndarray: Total demand for each firm
        """
        return self.functions["demand_for_goods"].compute_demand(
            sell_real=self.ts.current("real_amount_sold"),
            excess_demand=self.ts.current("real_excess_demand"),
        )

    def compute_nominal_production(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate nominal value of production.

        Args:
            current_good_prices (np.ndarray): Current prices for valuation

        Returns:
            np.ndarray: Nominal production value for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (current_good_prices + _emt)[self.states["Industry"]] * self.ts.current("production")

    def compute_inventory(self) -> np.ndarray:
        """Calculate end-of-period inventory levels.

        Considers:
        - Previous inventory
        - Current production
        - Sales
        - Depreciation

        Returns:
            np.ndarray: Updated inventory levels for each firm
        """
        return (1 - np.array(self.depreciation_rates)[self.states["Industry"]]) * np.maximum(
            0.0,
            self.ts.current("inventory") + self.ts.current("production") - self.ts.current("real_amount_sold"),
        )

    def compute_nominal_inventory(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate nominal value of inventories.

        Args:
            current_good_prices (np.ndarray): Current prices for valuation

        Returns:
            np.ndarray: Nominal inventory value for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (current_good_prices + _emt)[self.states["Industry"]] * self.ts.current("inventory")

    def compute_used_intermediate_inputs(self):
        """Calculate intermediate inputs used in production.

        Determines actual intermediate input usage based on:
        - Realized production
        - Input-output coefficients
        - Available input stocks
        - Input criticality requirements

        Returns:
            np.ndarray: Used intermediate inputs for each firm
        """
        return self.functions["production"].compute_intermediate_inputs_used(
            realised_production=self.ts.current("production"),
            intermediate_inputs_productivity_matrix=self.get_effective_intermediate_coefficients(),
            intermediate_inputs_stock=self.ts.current("intermediate_inputs_stock"),
            goods_criticality_matrix=self.goods_criticality_matrix,
            substitution_bundle_matrix=self.substitution_bundles,
        )

    def compute_used_intermediate_inputs_costs(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate cost of intermediate inputs used in production.

        Args:
            current_good_prices (np.ndarray): Current prices for inputs

        Returns:
            np.ndarray: Cost of used intermediate inputs for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (self.ts.current("used_intermediate_inputs") * (current_good_prices + _emt)).sum(axis=1)

    def compute_intermediate_inputs_stock(self) -> np.ndarray:
        """Calculate end-of-period intermediate input stocks.

        Updates stocks based on:
        - Previous stocks
        - Inputs used in production
        - New purchases

        Returns:
            np.ndarray: Updated intermediate input stocks
        """
        return np.maximum(
            0.0,
            self.ts.current("intermediate_inputs_stock")
            - self.ts.current("used_intermediate_inputs")
            + self.ts.current("real_amount_bought_as_intermediate_inputs"),
        )

    def compute_intermediate_inputs_stock_value(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate value of intermediate input stocks.

        Args:
            current_good_prices (np.ndarray): Current prices for valuation

        Returns:
            np.ndarray: Value of intermediate input stocks for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (self.ts.current("intermediate_inputs_stock") * (current_good_prices + _emt)).sum(axis=1)

    def compute_used_capital_inputs(self):
        """Calculate capital inputs used in production.

        Determines actual capital input usage based on:
        - Realized production
        - Capital productivity coefficients
        - Available capital stocks
        - Input criticality requirements

        Returns:
            np.ndarray: Used capital inputs for each firm
        """
        return self.functions["production"].compute_capital_inputs_used(
            realised_production=self.ts.current("production"),
            capital_inputs_depreciation_matrix=self.base_capital_inputs_depreciation_matrix[
                :, self.states["Industry"]
            ].T,
            capital_inputs_stock=self.ts.current("capital_inputs_stock"),
            goods_criticality_matrix=self.goods_criticality_matrix,
            substitution_bundle_matrix=self.substitution_bundles,
        )

    def compute_used_capital_inputs_costs(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate cost of capital inputs used in production.

        Args:
            current_good_prices (np.ndarray): Current prices for inputs

        Returns:
            np.ndarray: Cost of used capital inputs for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (self.ts.current("used_capital_inputs") * (current_good_prices + _emt)).sum(axis=1)

    def compute_expected_capital_inputs_stock_value(
        self,
        current_good_prices: np.ndarray,
        estimated_inflation: float,
        extra_marginal_taxes: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Calculate expected future value of capital input stocks.

        Estimates future value considering:
        - Current stock levels
        - Current prices
        - Expected inflation

        Args:
            current_good_prices (np.ndarray): Current prices for valuation
            estimated_inflation (float): Expected inflation rate

        Returns:
            np.ndarray: Expected value of capital input stocks for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (1 + estimated_inflation) * (self.ts.current("capital_inputs_stock") * (current_good_prices + _emt)).sum(axis=1)

    def _capital_coefficients_for_limit(self) -> np.ndarray:
        """Opt-in (CEC runs): goods named by index in CEC_NONBINDING_CAPITAL never cap production."""
        import os
        cap = self.get_effective_capital_coefficients()
        raw = os.environ.get("CEC_NONBINDING_CAPITAL")
        if not raw:
            return cap
        cap = np.array(cap, dtype=float)
        cap[:, [int(x) for x in raw.split(",")]] = np.inf
        return cap

    def compute_capital_inputs_stock(self) -> np.ndarray:
        """Calculate end-of-period capital input stocks.

        Updates stocks considering:
        - Previous stocks
        - Used inputs
        - New purchases
        - Implementation delays

        Returns:
            np.ndarray: Updated capital input stocks
        """
        hist_bought_capital = np.array(self.ts.historic("real_amount_bought_as_capital_goods")[1:])
        delayed_bought_capital = np.zeros((self.ts.current("n_firms"), self.n_industries))
        for g in range(self.n_industries):
            delay = self.capital_inputs_delay[g]
            if delay < hist_bought_capital.shape[0]:
                delayed_bought_capital[:, g] = hist_bought_capital[-delay - 1, :, g]

        return np.maximum(
            0.0,
            self.ts.current("capital_inputs_stock") - self.ts.current("used_capital_inputs") + delayed_bought_capital,
        )

    def compute_capital_inputs_stock_value(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate value of capital input stocks.

        Args:
            current_good_prices (np.ndarray): Current prices for valuation

        Returns:
            np.ndarray: Value of capital input stocks for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        return (self.ts.current("capital_inputs_stock") * (current_good_prices + _emt)).sum(axis=1)

    def compute_total_inventory_change(self) -> np.ndarray:
        """Calculate nominal change in inventory value.

        Returns:
            np.ndarray: Change in inventory value for each firm
        """
        return self.ts.current("price") * (self.ts.current("inventory") - self.ts.prev("inventory"))

    def compute_taxes_paid_on_production(self, taxes_less_subsidies_rates: np.ndarray) -> np.ndarray:
        """Calculate taxes paid on production.

        Args:
            taxes_less_subsidies_rates (np.ndarray): Net tax rates by industry

        Returns:
            np.ndarray: Production taxes paid by each firm
        """
        return (
            taxes_less_subsidies_rates[self.states["Industry"]]
            * self.ts.current("production")
            * self.ts.current("price")
        )

    def compute_consumer_taxes_paid(
                self,
                use_PST: bool,
                tau_vat_firm: np.ndarray,
            ) -> np.ndarray:
            """Calculate consumer taxes paid on intermediate consumption.
    
            Args:
                use_PST (bool): Toggle for whether to use PST (True) or use VAT (False)
                tau_vat_firm (np.ndarray): Value added tax rates
    
            Returns:
                np.ndarray: consumer taxes paid by each firm
            """
            debug = False
            
            # NOTE: used_intermediate_inputs[firm index,input index]
            # TODO: Consider whether self.ts.used_capital_inputs_costs should be added too
            if use_PST:
                consumer_taxes_paid = ( 
                        self.ts.current("used_intermediate_inputs") 
                        * self.ts.current("price")[None, :]
                        * tau_vat_firm[None, :]
                    ).sum(axis=1)
            else:   # use for modeling VAT
                input_value = (
                        self.ts.current("used_intermediate_inputs") 
                        * self.ts.current("price")[None, :]
                        * tau_vat_firm[None, :]
                    ).sum(axis=1)

                output_value = (
                    self.ts.current("real_amount_sold")
                    * self.ts.current("price") 
                    * tau_vat_firm
                )

                # Measure the change in value of the output and input
                consumer_taxes_paid = output_value - input_value

            # NOTE: Assumes that firms that consume taxable inputs but sell non-taxable products can fully recover consumption tax costs
            consumer_taxes_paid[tau_vat_firm == 0] = 0        

            # Compare methods for calculating consumer_taxes_paid
            if debug:

                for i in range(len(consumer_taxes_paid)):
                    a = consumer_taxes_paid[i]
                    b = tau_vat_firm[i]
                    print (f"consumer[{i}] {a:.3e} tax[{i}] {b:.2f}")
                    # diff = ((a - b) / ((a + b) / 2) * 100)
                    # print (f"consumer[{i}] {a:.3e} tax[{i}] {b:.3e} % diff {diff:.2f}")
            
            return consumer_taxes_paid

    def compute_profits(self) -> np.ndarray:
        """Calculate profits for each firm.

        Computes:
        Revenue
        - Wages
        - Input costs
        - Production taxes
        - Intermediate Consumption taxes
        - Interest

        Returns:
            np.ndarray: Profits for each firm
        """
        return (
            self.ts.current("price") * self.ts.current("production")
            - self.ts.current("total_wage")
            - self.ts.current("used_intermediate_inputs_costs")
            - self.ts.current("used_capital_inputs_costs")
            - self.ts.current("taxes_paid_on_production")
            - self.ts.current("interest_paid")
        )

    def compute_unit_costs(self) -> np.ndarray:
        """Calculate unit costs of production.

        Includes:
        - Wages
        - Input costs
        - Production taxes
        Per unit of output

        Returns:
            np.ndarray: Unit costs for each firm
        """
        return np.divide(
            self.ts.current("total_wage")
            + self.ts.current("used_intermediate_inputs_costs")
            + self.ts.current("used_capital_inputs_costs")
            + self.ts.current("taxes_paid_on_production")
            + self.ts.current("consumer_tax_paid"),
            self.ts.current("production"),
            out=np.zeros_like(self.ts.current("production")),
            where=self.ts.current("production") != 0.0,
        )

    def compute_corporate_taxes_paid(self, tau_firm: float) -> np.ndarray:
        """Calculate corporate income taxes.

        Args:
            tau_firm (float): Corporate tax rate

        Returns:
            np.ndarray: Corporate taxes paid by each firm
        """
        return tau_firm * np.maximum(0.0, self.ts.current("profits"))

    def compute_deposits(self) -> np.ndarray:
        """Calculate end-of-period deposit balances.

        Updates deposits based on:
        - Previous balance
        - Sales revenue
        - Costs and expenses
        - Taxes
        - Credit flows

        Returns:
            np.ndarray: Updated deposit balances for each firm
        """
        return (
            self.ts.current("deposits")
            + self.ts.current("nominal_amount_sold_in_lcu")
            - self.ts.current("total_wage")
            - self.ts.current("used_intermediate_inputs_costs")
            - self.ts.current("used_capital_inputs_costs")
            - self.ts.current("taxes_paid_on_production")
            - self.ts.current("consumer_tax_paid")
            - self.ts.current("corporate_taxes_paid")
            - self.ts.current("interest_paid")
            + self.ts.current("received_credit")
            - self.ts.current("debt_installments")
        )

    def compute_gross_operating_surplus_mixed_income(self) -> np.ndarray:
        """Calculate gross operating surplus and mixed income.

        Computes operating surplus as:
        Revenue from sales
        + Change in inventories
        - Wages
        - Intermediate input costs
        - Production taxes

        Returns:
            np.ndarray: Gross operating surplus for each firm
        """
        return (
            self.ts.current("nominal_amount_sold_in_lcu")
            + self.ts.current("price") * (self.ts.current("inventory") - self.ts.prev("inventory"))
            - self.ts.current("total_wage")
            - self.ts.current("used_intermediate_inputs_costs")
            - self.ts.current("taxes_paid_on_production")
        )

    def handle_insolvency(self, credit_market: CreditMarket) -> float:
        """Process insolvent firms and compute non-performing loan ratios.

        Handles firms that become insolvent by:
        - Marking them as insolvent based on equity and deposits
        - Removing their outstanding loans
        - Zeroing their deposits and equity
        - Computing the non-performing loan ratio

        Args:
            credit_market (CreditMarket): Credit market for loan processing

        Returns:
            float: Non-performing loan ratio for firm loans
        """
        self.states["is_insolvent"] = self.functions["demography"].handle_firm_insolvency(
            current_firm_is_insolvent=self.states["is_insolvent"],
            current_firm_equity=self.ts.current("equity"),
            current_firm_deposits=self.ts.current("deposits"),
        )

        # Remove loans
        insolvent_firms = np.where(self.states["is_insolvent"])[0]
        bad_firm_loans = credit_market.remove_loans_to_firm(insolvent_firms)

        # Update deposits
        new_firm_deposits = self.ts.current("deposits")
        new_firm_deposits[self.states["is_insolvent"]] = 0.0
        self.ts.deposits.pop()
        self.ts.deposits.append(new_firm_deposits)

        # Update equity
        new_firm_equity = self.ts.current("equity")
        new_firm_equity[self.states["is_insolvent"]] = 0.0
        self.ts.equity.pop()
        self.ts.equity.append(new_firm_equity)

        # Calculate the NPL ratio for firm loans
        total_loans_granted = (
            credit_market.ts.current("total_outstanding_loans_granted_firms_short_term")[0]
            + credit_market.ts.current("total_outstanding_loans_granted_firms_long_term")[0]
        )
        if total_loans_granted == 0.0:
            return 0.0
        else:
            return bad_firm_loans / total_loans_granted

    def compute_equity(self, current_good_prices: np.ndarray, extra_marginal_taxes: Optional[np.ndarray] = None) -> np.ndarray:
        """Calculate equity value for each firm.

        Computes firm equity as:
        Assets (inventory, materials, capital, deposits)
        - Liabilities (debt)

        Args:
            current_good_prices (np.ndarray): Current prices for valuation

        Returns:
            np.ndarray: Equity values for each firm
        """
        _emt = (
            np.zeros_like(current_good_prices) if extra_marginal_taxes is None else extra_marginal_taxes
        )
        material = np.dot(self.ts.current("intermediate_inputs_stock"), (current_good_prices + _emt))
        capital = np.dot(self.ts.current("capital_inputs_stock"), (current_good_prices + _emt))
        return (
            self.ts.current("inventory") * self.ts.current("price")
            + material
            + capital
            + self.ts.current("deposits")
            - self.ts.current("debt")
        )

    def compute_insolvency_rate(self) -> tuple[float, np.ndarray]:
        """Calculate insolvency statistics.

        Returns:
            tuple[float, np.ndarray]: Overall insolvency rate and count by industry
        """
        firm_insolvency_rate = self.states["is_insolvent"].mean()
        num_insolvent_firms_by_sector = np.zeros(self.n_industries)
        for g in range(self.n_industries):
            num_insolvent_firms_by_sector[g] = np.sum(self.states["is_insolvent"][self.states["Industry"] == g])
        self.states["is_insolvent"] = np.full(self.ts.current("n_firms"), False)
        return firm_insolvency_rate, num_insolvent_firms_by_sector

    def compute_total_debt(self) -> float:
        """Calculate total debt across all firms.

        Returns:
            float: Aggregate firm debt
        """
        return self.ts.current("debt").sum()

    def update_emissions(
        self,
        readjusted_factors: np.ndarray,
        emitting_indices: list | np.ndarray,
        use_emission_multiplier: bool = False,
        readjusted_factors_ch4: Optional[np.ndarray] = None,
        emitting_indices_ch4: Optional[list | np.ndarray] = None,
        b06_oil_emission_share: Optional[float] = None,
    ):
        """Update emissions from production activities.

        Calculates emissions from:
        - Intermediate input use
        - Capital input use
        Tracks emissions by source (coal, gas, oil, refined products)

        When use_emission_multiplier is True and emission_fractions.co2 is available
        (shape: n_emitting x n_industries), each firm's slice is scaled by its
        industry-specific CO2 fraction multiplier before applying the emission factors.

        Args:
            readjusted_factors (np.ndarray): CO2 emission factors per unit (shape: n_emitting)
            emitting_indices (list | np.ndarray): CO2 emitting sector indices
            use_emission_multiplier (bool): Whether to apply industry-specific CO2 fraction multipliers
            readjusted_factors_ch4 (Optional[np.ndarray]): CH4 emission factors per unit
            emitting_indices_ch4 (Optional[list | np.ndarray]): CH4 emitting sector indices
        """
        used_intermediate_inputs = self.compute_used_intermediate_inputs()
        used_capital_inputs = self.compute_used_capital_inputs()

        # Apply per-industry CO2 fraction multipliers when enabled.
        # emission_fractions.co2 has shape (n_emitting, n_industries); transposed and
        # indexed by each firm's industry gives (n_firms, n_emitting) multipliers.
        if use_emission_multiplier and self.emission_fractions is not None and self.emission_fractions.co2 is not None:
            firm_industries = self.states["Industry"]
            emitting_fractions = self.emission_fractions.co2.T[firm_industries]
            inputs_slice = used_intermediate_inputs[:, emitting_indices] * emitting_fractions
            capital_slice = used_capital_inputs[:, emitting_indices] * emitting_fractions
        else:
            inputs_slice = used_intermediate_inputs[:, emitting_indices]
            capital_slice = used_capital_inputs[:, emitting_indices]

        inputs_emissions = inputs_slice @ readjusted_factors
        capital_emissions = capital_slice @ readjusted_factors

        refining_firms = self.states["Industry"] == emitting_indices[-1]
        inputs_emissions[refining_firms] = 0
        capital_emissions[refining_firms] = 0

        self.ts.inputs_emissions.append(inputs_emissions)
        self.ts.capital_emissions.append(capital_emissions)

        if emitting_indices_ch4 is not None and readjusted_factors_ch4 is not None:
            # CH4 factors are tCO2e per unit of the EMITTING sector's OWN production
            # (agriculture's enteric and manure methane, landfills, oil-and-gas fugitives:
            # CH4EmissionsDataCAN.from_reader divides the inventory by that sector's
            # production). They belong to the producer. Until 2026-10-28 they were applied
            # like the fuel factors, to every firm's PURCHASES of those sectors' output, so
            # food processing inherited agriculture's methane (~18 Mt/yr in Ontario, the
            # largest OBPS charge in the province) and buyers of waste services inherited
            # landfill methane, while the emitters themselves carried none.
            production = np.asarray(self.ts.current("production"), dtype=float)
            firm_industry = np.asarray(self.states["Industry"])
            inputs_emissions_ch4 = np.zeros(len(production))
            for k, j in enumerate(np.asarray(emitting_indices_ch4).ravel()):
                mask = firm_industry == int(j)
                # Factor per base-year LCU of production x REAL production: methane
                # scales with the sector's real output (the country passes the
                # unadjusted factors for CH4).
                inputs_emissions_ch4[mask] = production[mask] * float(readjusted_factors_ch4[k])
            capital_emissions_ch4 = np.zeros(len(production))
            self.ts.inputs_emissions_ch4.append(inputs_emissions_ch4)
            self.ts.capital_emissions_ch4.append(capital_emissions_ch4)

        inputs_emissions_disaggregated = inputs_slice * readjusted_factors
        capital_emissions_disaggregated = capital_slice * readjusted_factors
        inputs_emissions_disaggregated[refining_firms] = 0
        capital_emissions_disaggregated[refining_firms] = 0

        if inputs_emissions_disaggregated.shape[1] == 4:
            gas_inputs = inputs_emissions_disaggregated[:, 1]
            oil_inputs = inputs_emissions_disaggregated[:, 2]
            refined_inputs = inputs_emissions_disaggregated[:, 3]
            gas_capital = capital_emissions_disaggregated[:, 1]
            oil_capital = capital_emissions_disaggregated[:, 2]
            refined_capital = capital_emissions_disaggregated[:, 3]
        else:
            # Merged OECD-50 scheme: column 1 is the blended oil-and-gas B06 sector.
            # Split it into exact Oil/Gas series with oil's emission share of the blend
            # (constant, computed at Country construction from the stored 4-factor
            # array); the two sum back to the merged column exactly.
            share = 0.5 if b06_oil_emission_share is None else float(b06_oil_emission_share)
            oil_inputs = share * inputs_emissions_disaggregated[:, 1]
            gas_inputs = (1.0 - share) * inputs_emissions_disaggregated[:, 1]
            refined_inputs = inputs_emissions_disaggregated[:, 2]
            oil_capital = share * capital_emissions_disaggregated[:, 1]
            gas_capital = (1.0 - share) * capital_emissions_disaggregated[:, 1]
            refined_capital = capital_emissions_disaggregated[:, 2]

        self.ts.coal_inputs_emissions.append(inputs_emissions_disaggregated[:, 0])
        self.ts.gas_inputs_emissions.append(gas_inputs)
        self.ts.oil_inputs_emissions.append(oil_inputs)
        self.ts.refined_products_inputs_emissions.append(refined_inputs)
        self.ts.coal_capital_emissions.append(capital_emissions_disaggregated[:, 0])
        self.ts.gas_capital_emissions.append(gas_capital)
        self.ts.oil_capital_emissions.append(oil_capital)
        self.ts.refined_products_capital_emissions.append(refined_capital)

    def compute_total_deposits(self) -> float:
        """Calculate total deposits across all firms.

        Returns:
            float: Aggregate firm deposits
        """
        return self.ts.current("deposits").sum()

    def save_to_h5(self, group: h5py.Group):
        """Save firm data to HDF5 format.

        Saves:
        - Time series data
        - Industry classifications
        - Firm-industry mapping

        Args:
            group (h5py.Group): HDF5 group to save data into
        """
        self.ts.write_to_h5("firms", group)

        firms_group = group["firms"]

        # Save industries DataFrame under 'firms_group'
        industries_df = self.industries_dataframe

        # Create a subgroup for industries under 'firms_group'
        industries_group = firms_group.create_group("industries")

        # Save the DataFrame to the HDF5 group
        self._save_dataframe_to_h5(industries_df, industries_group)

    @staticmethod
    def _save_dataframe_to_h5(df: pd.DataFrame, group: h5py.Group):
        """
        Saves a DataFrame to an HDF5 group.

        Args:
            df (pd.DataFrame): The DataFrame to save.
            group (h5py.Group): The HDF5 group to save data into.
        """
        # Save index
        group.create_dataset("Firm_ID", data=df.index.values, dtype="int")

        # Save industry names as variable-length UTF-8 strings
        dt = h5py.string_dtype(encoding="utf-8")
        industry_names = df["Industry"].values
        group.create_dataset("Industry", data=industry_names, dtype=dt)

    def total_sales(self):
        """Get aggregate sales across all firms.

        Returns:
            float: Total firm sales
        """
        return self.ts.get_aggregate("total_sales")

    def total_used_input_costs(self):
        """Get aggregate intermediate input costs.

        Returns:
            float: Total intermediate input costs
        """
        return self.ts.get_aggregate("used_intermediate_inputs_costs")

    def get_total_inputs_emissions(self):
        """Get total emissions from intermediate inputs.

        Returns:
            float: Total input-related emissions
        """
        return self.ts.get_aggregate("inputs_emissions")

    def get_disaggregated_input_emissions(self, input_name: str):
        """Get emissions for specific input type.

        Args:
            input_name (str): Name of input type

        Returns:
            float: Emissions for specified input
        """
        return self.ts.get_aggregate(f"{input_name}_inputs_emissions")

    def get_disaggregated_capital_emissions(self, input_name: str):
        """Get capital emissions for specific input type.

        Args:
            input_name (str): Name of input type

        Returns:
            float: Capital emissions for specified input
        """
        return self.ts.get_aggregate(f"{input_name}_capital_emissions")

    def get_total_capital_emissions(self):
        """Get total emissions from capital use.

        Returns:
            float: Total capital-related emissions
        """
        return self.ts.get_aggregate("capital_emissions")

    def total_bought_input_costs(self):
        """Get aggregate cost of purchased inputs.

        Returns:
            float: Total input purchase costs
        """
        return self.ts.get_aggregate("total_intermediate_inputs_bought_costs")

    def total_operating_surplus(self):
        """Get aggregate operating surplus.

        Returns:
            float: Total gross operating surplus
        """
        return self.ts.get_aggregate("gross_operating_surplus_mixed_income")

    def total_wages(self):
        """Get aggregate wage payments.

        Returns:
            float: Total wages paid
        """
        return self.ts.get_aggregate("total_wage")

    def total_inventory_change(self):
        """Get aggregate change in inventories.

        Returns:
            float: Total inventory value change
        """
        return self.ts.get_aggregate("total_inventory_change")

    def total_capital_bought(self):
        """Get aggregate capital purchases.

        Returns:
            float: Total capital goods bought
        """
        return self.ts.get_aggregate("total_capital_inputs_bought_costs")

    def total_production(self):
        """Get aggregate production.

        Returns:
            float: Total production quantity
        """
        return self.ts.get_aggregate("production")

    def total_profits(self):
        """Get aggregate profits.

        Returns:
            float: Total firm profits
        """
        return self.ts.get_aggregate("profits")

    def total_taxes_paid_on_production(self):
        """Get aggregate production taxes paid.

        Returns:
            float: Total production taxes
        """
        return self.ts.get_aggregate("taxes_paid_on_production")

    def increase_industry_input_productivity(self, producing_industry: str, input_industry: str, increase_pct: float):
        producing_index = self.industries.index(producing_industry)
        input_index = self.industries.index(input_industry)

        self.base_intermediate_inputs_productivity_matrix[input_index, producing_index] *= 1 + increase_pct

    def link(
        self,
        comparable_codes: list[str],
        energy_bundle_codes: list[str],
        *,
        energy_intensity: pd.DataFrame | None = None,
        anchor_energy_intensity: pd.DataFrame | None = None,
        capital_intensity: pd.DataFrame | None = None,
        anchor_capital_intensity: pd.DataFrame | None = None,
        is_anchor: bool = False,
        reset_multipliers: bool = True,
        linkage_owns_coefficients: bool = False,
        additive_intensity: bool = False,
        transition_capital=None,
        excluded_pairs: set[tuple[str, str]] | None = None,
    ) -> None:
        """Adjust productivity matrices using CIMS linkage data (no file I/O).

        ``excluded_pairs``: (industry code, energy code) pairs the linkage must NOT
        write -- feedstock purchases (refinery <- crude, chemicals <- gas) whose IO
        coefficient is mostly non-energy input and must scale with output, not with
        the source's end-use FUEL path.  See ``feedstock_pairs`` in run_cims_linkage.

        Directly *sets* each comparable industry's energy-per-unit-output
        coefficient toward the CIMS engineering result, index-anchored to a
        base/anchor year.  Because the macroABM production technology is
        Leontief (``used_input = production / productivity``), ``productivity``
        is the reciprocal of energy-per-output, so this is a direct assignment
        rather than a search.  Anchoring on the macroABM's own base-year
        coefficient keeps the units (monetary IO intensities) and eliminates a
        base-year level shock.  Both the energy (intermediate) and investment
        (capital) channels are overwritten.  (A legacy damped "nudge" method
        existed and was removed 2026-08 as unreachable; see git history.)

        NOTE: this mutates the *base* coefficient matrices.  The affected
        firm-level tech multipliers are reset to 1 (unless
        ``reset_multipliers=False``) so the *effective* energy mix equals the
        CIMS target at each milestone; between milestones the model is free to
        drift them again (e.g. bundle arbitrage), which is what lets the
        macroABM substitute across the 5-year period.

        Args:
            comparable_codes: Industry codes with a CIMS counterpart.
            energy_bundle_codes: Energy-input codes (columns to update).
            energy_intensity: current-year energy-per-output matrix.
            anchor_energy_intensity: anchor-year energy-per-output matrix.
            capital_intensity / anchor_capital_intensity: same for the capital
                (investment) channel.
            is_anchor: True when this call is at the anchor year; captures the
                macroABM baseline effective coefficients and leaves the model
                otherwise unchanged (index = 1).
            reset_multipliers: reset the affected energy-column tech multipliers
                to 1 at each milestone so the effective mix is overwritten.
        """
        self._link_intensity_target(
            comparable_codes,
            energy_bundle_codes,
            energy_intensity=energy_intensity,
            anchor_energy_intensity=anchor_energy_intensity,
            capital_intensity=capital_intensity,
            anchor_capital_intensity=anchor_capital_intensity,
            is_anchor=is_anchor,
            reset_multipliers=reset_multipliers,
            linkage_owns_coefficients=linkage_owns_coefficients,
            additive_intensity=additive_intensity,
            transition_capital=transition_capital,
            excluded_pairs=excluded_pairs,
        )

    def _link_intensity_target(
        self,
        comparable_codes: list[str],
        energy_bundle_codes: list[str],
        *,
        energy_intensity: pd.DataFrame | None,
        anchor_energy_intensity: pd.DataFrame | None,
        capital_intensity: pd.DataFrame | None,
        anchor_capital_intensity: pd.DataFrame | None,
        is_anchor: bool,
        reset_multipliers: bool,
        linkage_owns_coefficients: bool = False,
        additive_intensity: bool = False,
        transition_capital=None,
        excluded_pairs: set[tuple[str, str]] | None = None,
    ) -> None:
        """Set energy/capital productivity toward the CIMS intensity target.

        See :meth:`link` for the method description.  On the anchor call this
        captures the macroABM's baseline effective coefficients (production-
        weighted across firms) and makes no other change; on later milestones it
        sets ``base[j, i] = baseline_eff[j, i] * anchor_intensity / current_intensity``
        (productivity is the reciprocal of intensity) and optionally resets the
        affected firm multipliers to 1.
        """
        industries_list = list(self.industries)
        industry_idx = np.asarray(self.states["Industry"])
        production = np.asarray(self.ts.current("production")).ravel()
        self._linkage_owns_coefficients = bool(linkage_owns_coefficients)

        valid_comparable = [c for c in comparable_codes if c in industries_list]
        valid_energy = [c for c in energy_bundle_codes if c in industries_list]

        # (industry, input) pairs this linkage writes, per multiplier state.  Used to hold
        # endogenous technical growth off coefficients the linkage owns.
        if not hasattr(self, "_linkage_owned_pairs"):
            self._linkage_owned_pairs: dict[str, set[tuple[int, int]]] = {}

        # (base matrix, multiplier state key, current intensity, anchor intensity, baseline attr)
        channels = [
            (
                self.base_intermediate_inputs_productivity_matrix,
                "intermediate_tech_multipliers",
                energy_intensity,
                anchor_energy_intensity,
                "_link_intermediate_baseline",
            ),
            (
                self.base_capital_inputs_productivity_matrix,
                "capital_tech_multipliers",
                capital_intensity,
                anchor_capital_intensity,
                "_link_capital_baseline",
            ),
        ]

        for base_matrix, mult_key, cur_intensity, anchor_intensity, baseline_attr in channels:
            if anchor_intensity is None:
                continue
            baseline = getattr(self, baseline_attr, None)
            if baseline is None:
                baseline = {}
                setattr(self, baseline_attr, baseline)
            multipliers = self.states.get(mult_key)

            for i_code in valid_comparable:
                i = industries_list.index(i_code)
                firms_i = np.where(industry_idx == i)[0]
                for j_code in valid_energy:
                    if excluded_pairs and (i_code, j_code) in excluded_pairs:
                        continue  # feedstock pair: the IO coefficient stays, scales with output
                    if j_code not in getattr(anchor_intensity, "columns", []):
                        continue
                    if i_code not in anchor_intensity.index:
                        continue
                    j = industries_list.index(j_code)

                    if is_anchor or (i_code, j_code) not in baseline:
                        # Capture the production-weighted effective coefficient
                        # as the macroABM baseline for this (industry, energy).
                        eff = _weighted_effective_coefficient(
                            base_matrix[j, i], multipliers, firms_i, j, production
                        )
                        if eff is None or not np.isfinite(eff) or eff <= 0.0:
                            continue
                        baseline[(i_code, j_code)] = float(eff)

                    baseline_eff = baseline.get((i_code, j_code))
                    if baseline_eff is None:
                        continue

                    a_int = float(anchor_intensity.loc[i_code, j_code])
                    c_int = (
                        float(cur_intensity.loc[i_code, j_code])
                        if cur_intensity is not None
                        and i_code in cur_intensity.index
                        and j_code in cur_intensity.columns
                        else a_int
                    )
                    if additive_intensity and mult_key == "intermediate_tech_multipliers":
                        # Additive share increments.  Ratio targeting multiplies CER's
                        # intensity growth onto the model's own baseline coefficient,
                        # which explodes wherever the two bases differ: the model's H49
                        # electricity share of energy is 6.1% against CER transport's
                        # 0.27% (H49 spans rail, transit and pipelines; CER transport is
                        # road-dominated), so CER's x15 share growth drove H49 to 74%
                        # electric and a x58 rise in its electricity use -- measured as
                        # the ENTIRE economy-wide overshoot (+118pp of firms' +112%).
                        # Adding CER's absolute share change, scaled by the sector's own
                        # anchor-year total-energy coefficient, transfers CER's mix
                        # change at the model's energy level instead: zero at the anchor
                        # (no discontinuity), symmetric for declining fuels, floored so
                        # a coefficient cannot go negative.
                        coeff_base = 1.0 / baseline_eff
                        sector_energy_coeff = sum(
                            1.0 / baseline[(i_code, jj)]
                            for jj in valid_energy
                            if (i_code, jj) in baseline and baseline[(i_code, jj)] > 0.0
                        )
                        coeff_t = coeff_base + sector_energy_coeff * (c_int - a_int)
                        coeff_t = max(coeff_t, 0.01 * coeff_base)
                        target = 1.0 / coeff_t
                    else:
                        target = _intensity_target_productivity(baseline_eff, a_int, c_int)
                    if target is None:
                        continue

                    base_matrix[j, i] = target
                    self._linkage_owned_pairs.setdefault(mult_key, set()).add((i, j))
                    if reset_multipliers and multipliers is not None:
                        multipliers[firms_i, j] = 1.0

        if transition_capital is not None:
            self._apply_transition_capital(
                transition_capital,
                valid_comparable,
                industries_list,
                industry_idx,
                production,
                is_anchor=is_anchor,
                reset_multipliers=reset_multipliers,
            )

    def anchor_energy_intensity(
        self,
        share_shifts: dict[tuple[int, int], float],
        energy_indices: list[int],
        *,
        max_step: float = 2.0,
        max_multiplier: float | None = None,
        energy_index: dict[int, float] | None = None,
        include_self: set[int] | None = None,
        pair_ratio: dict[tuple[int, int], float] | None = None,
        exclude_pairs: set[tuple[int, int]] | None = None,
        mix_renormalise: bool = True,
    ) -> dict[str, float]:
        """Pin each industry's energy use PER UNIT OF ITS OWN OUTPUT, fuel mix from the source.

        Alternative to :meth:`anchor_energy_quantities`, which pins absolute QUANTITIES
        (anchor x source growth ratio).  That design blows up on tiny source bases (ratios
        in the hundreds), needs a province-total rescale that then starves every other
        industry, and -- because a quantity is held while output moves -- raises the
        coefficient whenever output falls.  Here the target is an intensity:

            target(i, j) = output_i(t) x E_i / Y_i x v_ij(t)
            v_ij(t) = renormalised max(0, v_ij(anchor) + share_shifts[(i, j)])

        E_i / Y_i is industry i's energy purchases per unit of output at the anchor (the
        model's IO base, held fixed); v_ij is fuel j's share of that energy bundle; the
        shift is the source's change in i's fuel mix (value shares at anchor-year prices,
        computed by the caller).  Shares are bounded by construction, so there is no
        tiny-base guard, no rescale, and no output feedback.  Closed loop as before: the
        correction compares last period's purchases with the target at last period's
        output and compounds a stored multiplier on the coefficient (``link`` rebuilds the
        matrix each milestone), bounded by *max_step* per call and *max_multiplier*.

        ``energy_index`` ({industry: index}): the source's energy use per unit of its own
        ACTIVITY relative to the anchor (efficiency), applied to E_i / Y_i; clipped to
        [0.2, 3]. Missing / non-finite -> 1 (energy per output held at the base).

        ``include_self`` (industry indices): energy industries whose purchases of their OWN
        output count as fuel use and are anchored with the rest (e.g. oil & gas producers'
        own gas). The default exclusion of the self-input exists because a sequential model
        cannot bootstrap a self-input from zero; these rows already buy it in the base.

        ``pair_ratio`` ({(industry, fuel): ratio}): explicit per-unit ratio vs the anchor for
        pairs set from another source than the fuel-mix shift -- the electricity sector's
        coal and gas per unit of output from COPPER's generation mix. target = output x
        (anchor purchase per unit of output) x ratio; a ratio of 0 walks the coefficient
        down by 1/max_step per call (coal phase-out). Rows only in *pair_ratio* touch only
        those pairs.

        ``exclude_pairs`` ({(industry, good)}): purchases that are FEEDSTOCK, not fuel
        (refineries' crude oil from B06), kept out of the energy bundle and left to ``link``.

        Returns a small summary for logging.
        """
        try:
            bought = np.asarray(self.ts.current("real_amount_bought_as_intermediate_inputs"), dtype=float)
            output = np.asarray(self.ts.current("production"), dtype=float).ravel()
        except Exception:  # noqa: BLE001 - before the first step there is nothing to read
            return {}
        if bought.ndim != 2 or bought.size == 0:
            return {}
        excluded = {(int(i), int(j)) for (i, j) in (exclude_pairs or set())}
        base_matrix = self.base_intermediate_inputs_productivity_matrix
        industry_idx = np.asarray(self.states["Industry"])
        multipliers = self.states.get("intermediate_tech_multipliers")
        energy = [int(k) for k in energy_indices if int(k) < bought.shape[1]]
        if not hasattr(self, "_intensity_anchor"):
            self._intensity_anchor: dict[int, tuple[float, dict[int, float]]] = {}
        if not hasattr(self, "_firm_intensity_multiplier"):
            self._firm_intensity_multiplier: dict[tuple[int, int], float] = {}
        if not hasattr(self, "_linkage_owned_pairs"):
            self._linkage_owned_pairs: dict[str, set[tuple[int, int]]] = {}

        # Only industries the caller covers (every source row, zero shift included, plus the
        # rows of *pair_ratio*); the rest keep whatever ``link`` wrote.
        self_rows = {int(i) for i in (include_self or set())}
        ratios = {(int(i), int(j)): float(v) for (i, j), v in (pair_ratio or {}).items()}
        shift_rows = {int(i) for (i, _j) in share_shifts}
        rows = sorted(shift_rows | {i for (i, _j) in ratios})
        n_written = n_capped = 0

        def write(i: int, k: int, firms_i, desired: float) -> None:
            nonlocal n_written, n_capped
            realised = float(np.nansum(bought[firms_i, k]))
            if realised <= 0.0:
                return  # zero purchases cannot be multiplied into a quantity
            if not np.isfinite(desired) or desired <= 0.0:
                desired = realised / max_step  # walk a zero target down
            step = float(min(max(desired / realised, 1.0 / max_step), max_step))
            mult = float(self._firm_intensity_multiplier.get((i, k), 1.0)) * step
            mult = float(min(max(mult, 1e-3), 1e3))
            if max_multiplier is not None and max_multiplier > 0.0 and mult > max_multiplier:
                mult = float(max_multiplier)
                n_capped += 1
            self._firm_intensity_multiplier[(i, k)] = mult
            current = float(base_matrix[k, i])
            if not np.isfinite(current) or current <= 0.0:
                return
            base_matrix[k, i] = current / mult
            self._linkage_owned_pairs.setdefault("intermediate_tech_multipliers", set()).add((i, k))
            if multipliers is not None:
                multipliers[firms_i, k] = 1.0
            n_written += 1

        for i in rows:
            firms_i = np.where(industry_idx == i)[0]
            if firms_i.size == 0:
                continue
            fuels = [k for k in energy if (k != i or i in self_rows) and (i, k) not in excluded]
            out_i = float(np.nansum(output[firms_i]))
            if i not in self._intensity_anchor:
                tot = sum(float(np.nansum(bought[firms_i, k])) for k in fuels)
                if out_i <= 0.0 or tot <= 0.0:
                    continue
                self._intensity_anchor[i] = (
                    tot / out_i,
                    {k: float(np.nansum(bought[firms_i, k])) / tot for k in fuels},
                )
            e0, v0 = self._intensity_anchor[i]
            if out_i <= 0.0:
                continue
            row_ratio_fuels = {k for (ii, k) in ratios if ii == i}
            for k in row_ratio_fuels:
                write(i, k, firms_i, out_i * e0 * v0.get(k, 0.0) * ratios[(i, k)])
            if i not in shift_rows:
                continue
            e_per_y = e0
            ei = float((energy_index or {}).get(i, 1.0))
            if np.isfinite(ei) and ei > 0.0:
                e_per_y = e0 * min(max(ei, 0.2), 3.0)
            mix_fuels = [k for k in fuels if k not in row_ratio_fuels]
            v = {k: max(0.0, v0.get(k, 0.0) + float(share_shifts.get((i, k), 0.0))) for k in mix_fuels}
            s_v = sum(v.values())
            if s_v <= 0.0:
                continue
            # The mix-shift fuels share what the ratio-set fuels do not take of the anchor bundle.
            share_left = max(0.0, 1.0 - sum(v0.get(k, 0.0) for k in row_ratio_fuels))
            for k in mix_fuels:
                if mix_renormalise:
                    write(i, k, firms_i, out_i * e_per_y * share_left * v[k] / s_v)
                else:
                    # Physical-ratio mode: the other fuels are set by their own ratios, so a
                    # tiny-base fuel takes its own shifted share, not a renormalised remainder.
                    write(i, k, firms_i, out_i * e_per_y * v[k])
        return {"pairs": n_written, "capped": n_capped}

    def anchor_energy_quantities(
        self,
        targets: dict[tuple[int, int], float],
        *,
        increments: dict[tuple[int, int], float] | None = None,
        energy_indices: list[int] | None = None,
        max_step: float = 2.0,
        conserve_total: dict[int, float] | None = None,
        max_multiplier: float | None = None,
    ) -> None:
        """Pin firms' REAL intermediate purchases of a good to an external quantity path.

        The firm analogue of :meth:`Households.anchor_energy_quantities`, and for the same
        reason.  ``_link_intensity_target`` is OPEN-loop: it writes a technical
        coefficient and never checks whether the purchase followed.  Measured on the
        2026-08-09 Net-zero run, row ``C20`` realised only 1-23% of the electricity share
        change the linkage had written for it (AB 0.07, ON 0.04, NS 0.01, QC 0.11,
        SK 0.16, BC 0.23), even though the written coefficients reproduce CER's industrial
        fuel shares exactly.  A coefficient is a desired ratio, not a delivered quantity:
        firms rescale it by their own multipliers, ration against available supply and
        substitute on relative price, and the target dissipates through all three.  The
        household channel, which closes the loop, tracks CER to within 2-7%.

        So read what was actually bought and correct toward the target.  This is the
        firm-side complement to ``linkage_owns_coefficients``: CER owns the quantity path
        for the pairs named in *targets*, the model owns everything else.

        Call this AFTER :meth:`link` in the same milestone.  ``link`` rebuilds
        ``base_intermediate_inputs_productivity_matrix`` from the anchor baseline every
        time, so the correction has to be re-applied on top of that rebuild -- and has to
        be CUMULATIVE and stored, or the rebuild would discard it and the coefficient
        would oscillate between corrected and uncorrected.

        Args:
            targets: ``{(industry index, good index): desired real quantity as an index on
                the anchor}``.  The anchor is whatever that pair actually bought on the
                first call, so an index of 1.0 is a no-op by construction.
            increments: ``{(industry index, good index): change in this good's demand
                expressed as a SHARE of that industry's total anchor-year energy demand}``.
                The additive alternative to an index, for pairs where the external model's
                own anchor is too small to divide by -- see below.
            energy_indices: the good indices that make up the energy total *increments* are
                measured against.  Required for *increments*, ignored otherwise.
            max_step: per-call bound on the adjustment.  The correction reads the last
                period's realised purchases, so it is one milestone behind; the bound
                stops that lag turning a large intensity change into an overshoot.
            conserve_total: ``{good index: the SOURCE's own total index for this good
                over the anchored rows}``.  Rescales this good's per-pair indices so the
                anchored TOTAL grows at the source's total rate, keeping the source's
                composition but not its arithmetic.  ``None`` (default) leaves every
                index exactly as passed -- bit-identical to the un-normalised channel.
            max_multiplier: optional cap on the stored per-pair coefficient multiplier
                (``None`` = uncapped, the original behaviour).

        **Why conserve_total exists.**  An index is a RATIO applied to the MODEL's
        base, and the model's base composition is not the source's.  Where a pair the
        source barely uses is large in the model, the source's growth ratio lands on an
        oversized base and the anchored total runs away from the path it is supposed to
        pin.  Measured on the 2026-08-25 CIMS-COPPER Net-zero run, Manitoba: CIMS's own
        firm-side electricity grows 3.02x by 2045 while the anchor delivered 8.14x,
        because excluding the residential row leaves the firm-side anchor dominated by
        transport pairs carrying an index of 7.22, and this model's ``H49`` spans rail,
        transit and pipelines where the source's freight is road-dominated.  Electricity
        went from 3.1% to 12.9% of Manitoba's intermediate spending, crowding out every
        other input, and the run collapsed from 2046 in all five seeds.

        This is the quantity-channel counterpart of ``additive_intensity``, which fixed
        exactly this ratio-onto-a-different-base failure for the COEFFICIENT channel,
        and it follows the rule the industry-energy-shape reweight already uses: pooled
        totals are conserved by construction, composition is the source's to set.
        Increment pairs are held FIXED and their desired levels are counted against the
        total, so the rescale falls entirely on the index pairs -- an increment is
        already a bounded level change and is not the thing that ran away.

        **Why increments exist.**  An index needs a base-year quantity in the denominator,
        and the external path has pairs whose base is essentially zero and whose target
        year is real -- electric vehicles in a small province, say.  Any positive base
        passes a ``base > 0`` test however tiny, so those pairs produce enormous indices
        (measured per province: up to 1800x, with PE and NL at a 95th percentile near
        280), firms are told to buy 1800x their base-year electricity, and the run
        collapses.  Aggregating provinces hides this by giving every pair a non-trivial
        denominator, so it is a latent fragility in the anchor rather than a property of
        per-province data.

        The fix is not to drop those pairs -- that silently discards real demand -- but to
        stop dividing by a number that is not there.  An increment carries the LEVEL
        change instead, made unit-free by both sides dividing by a denominator that is
        well determined: the industry's total energy.  ``delta`` of 0.4 means "this fuel
        grew by 40% of the industry's base-year energy", and this method converts that to
        model units with the industry's OWN anchor-year energy purchases:

            desired = anchor(i, j) + delta * total anchor energy of industry i

        which is well defined at a zero base and bounded by the industry's energy scale,
        which is exactly what the ratio was not.
        """
        if not targets and not increments:
            return
        try:
            bought = np.asarray(
                self.ts.current("real_amount_bought_as_intermediate_inputs"), dtype=float
            )
        except Exception:  # noqa: BLE001 - before the first step there is nothing to read
            return
        if bought.ndim != 2 or bought.size == 0:
            return

        base_matrix = self.base_intermediate_inputs_productivity_matrix
        industry_idx = np.asarray(self.states["Industry"])
        multipliers = self.states.get("intermediate_tech_multipliers")

        if not hasattr(self, "_linkage_owned_pairs"):
            self._linkage_owned_pairs: dict[str, set[tuple[int, int]]] = {}
        if not hasattr(self, "_firm_quantity_anchor"):
            self._firm_quantity_anchor: dict[tuple[int, int], float] = {}
        if not hasattr(self, "_firm_quantity_multiplier"):
            self._firm_quantity_multiplier: dict[tuple[int, int], float] = {}
        if not hasattr(self, "_firm_energy_anchor_total"):
            self._firm_energy_anchor_total: dict[int, float] = {}

        # One entry per pair.  An increment WINS over an index for the same pair: the
        # index is precisely what the caller's guard rejected for it.
        specs: dict[tuple[int, int], tuple[str, float]] = {
            (int(i), int(j)): ("index", float(v)) for (i, j), v in targets.items()
        }
        for (i, j), delta in (increments or {}).items():
            specs[(int(i), int(j))] = ("increment", float(delta))

        # Capture the energy totals BEFORE applying anything, and on EVERY call rather
        # than only on calls that carry an increment.  Measured later they would embed
        # corrections this method had already made, and the increment would be scaled by
        # a moving denominator instead of the anchor-year one it was derived against --
        # and the first increment necessarily arrives a milestone AFTER the first call,
        # because at the anchor year the external level change is zero by construction.
        energy_j = [int(k) for k in (energy_indices or [])]
        if energy_j:
            for (i, _j) in specs:
                if i in self._firm_energy_anchor_total:
                    continue
                firms_i = np.where(industry_idx == i)[0]
                total = 0.0
                for k in energy_j:
                    # Exclude the self-input, as the caller's denominator does: an energy
                    # sector's purchases of its own output are not anchored at all.
                    if k == i or k >= bought.shape[1] or firms_i.size == 0:
                        continue
                    v = float(np.nansum(bought[firms_i, k]))
                    if np.isfinite(v) and v > 0.0:
                        total += v
                self._firm_energy_anchor_total[i] = total

        # PASS 1 -- resolve every pair to a desired LEVEL, without touching the matrix.
        # Separated from the write below so `conserve_total` can rescale a good's index
        # pairs against the totals they collectively imply.
        resolved: dict[tuple[int, int], tuple[str, float, float, np.ndarray]] = {}
        for (i, j), (kind, value) in specs.items():
            if not np.isfinite(value) or (kind == "index" and value <= 0.0):
                continue
            if j >= bought.shape[1] or j >= base_matrix.shape[0] or i >= base_matrix.shape[1]:
                continue
            firms_i = np.where(industry_idx == i)[0]
            if firms_i.size == 0:
                continue
            realised = float(np.nansum(bought[firms_i, j]))
            if not np.isfinite(realised) or realised <= 0.0:
                # A pair the model does not buy at all cannot be reached from here: the
                # correction travels through a MULTIPLIER on an existing coefficient, and
                # nothing multiplies zero into a quantity.  Not the case the increment is
                # for, which is a real model purchase against a missing external base.
                continue
            anchor = self._firm_quantity_anchor.setdefault((i, j), realised)
            if anchor <= 0.0:
                continue
            if kind == "index":
                desired = anchor * value
            else:
                total = float(self._firm_energy_anchor_total.get(i, 0.0))
                if not np.isfinite(total) or total <= 0.0:
                    continue
                desired = anchor + value * total
            if not np.isfinite(desired) or desired <= 0.0:
                # A negative increment big enough to zero the pair out: let the step bound
                # below walk it down instead of writing a non-positive coefficient.
                desired = anchor * (1.0 / max_step)
            resolved[(i, j)] = (kind, desired, realised, firms_i)

        # PASS 2 -- per good, rescale the INDEX pairs so the anchored total grows at the
        # source's own total rate.  Increment desires are subtracted first and left
        # untouched; a good whose increments alone already exceed the target total is
        # left alone rather than driven negative.
        for j_good, total_index in (conserve_total or {}).items():
            j_good = int(j_good)
            if not np.isfinite(total_index) or total_index <= 0.0:
                continue
            anchor_sum = sum(self._firm_quantity_anchor[(i, j)]
                             for (i, j) in resolved if j == j_good)
            idx_sum = sum(d for (i, j), (k, d, _r, _f) in resolved.items()
                          if j == j_good and k == "index")
            inc_sum = sum(d for (i, j), (k, d, _r, _f) in resolved.items()
                          if j == j_good and k != "index")
            if anchor_sum <= 0.0 or idx_sum <= 0.0:
                continue
            target_idx_sum = anchor_sum * float(total_index) - inc_sum
            if not np.isfinite(target_idx_sum) or target_idx_sum <= 0.0:
                continue
            scale = target_idx_sum / idx_sum
            if not np.isfinite(scale) or scale <= 0.0:
                continue
            for key, (kind, desired, realised, firms_i) in list(resolved.items()):
                if key[1] == j_good and kind == "index":
                    resolved[key] = (kind, desired * scale, realised, firms_i)

        # PASS 3 -- write the corrections.
        for (i, j), (kind, desired, realised, firms_i) in resolved.items():
            # `realised` already embeds the multiplier in force last milestone, so the
            # ratio is the ADDITIONAL factor needed and compounds onto the stored one.
            step = float(min(max(desired / realised, 1.0 / max_step), max_step))
            mult = float(self._firm_quantity_multiplier.get((i, j), 1.0)) * step
            mult = float(min(max(mult, 1e-3), 1e3))
            if max_multiplier is not None and np.isfinite(max_multiplier) and max_multiplier > 0.0:
                # Cap on how far the anchor may raise this pair's input coefficient over
                # the IO base.  The anchor pins a QUANTITY, so when the buyer's output
                # falls the coefficient rises to hold it; on a tiny external base (SK
                # agriculture electricity, ~400x in Net-zero) that took electricity from
                # 0.8% to 22% of the buyer's output value.
                mult = float(min(mult, max_multiplier))
            self._firm_quantity_multiplier[(i, j)] = mult
            # The matrix holds PRODUCTIVITY, the reciprocal of the input coefficient, so
            # buying more per unit of output means dividing it.
            current = float(base_matrix[j, i])
            if not np.isfinite(current) or current <= 0.0:
                continue
            base_matrix[j, i] = current / mult
            self._linkage_owned_pairs.setdefault("intermediate_tech_multipliers", set()).add(
                (i, j)
            )
            if multipliers is not None:
                multipliers[firms_i, j] = 1.0

    def realised_vs_written_intensity(
        self,
        pairs: list[tuple[str, str]],
        industries: list[str],
    ) -> dict[str, dict[str, float]]:
        """Realised energy per unit of output over the written coefficient, per pair.

        The open-loop check for rows that keep the linkage's intensity target but are
        exempt from the quantity anchor (``intensity_only_sectors`` in
        ``run_cims_linkage``): ``sum(bought[firms_i, j]) / sum(production[firms_i])``
        last step, divided by the production-weighted effective input coefficient
        (the reciprocal of productivity) the linkage wrote.  A ratio of 1 means the
        firms bought exactly the written intensity; the same ratio across fuels means
        the MIX is the written one even where the level is not (stock timing or
        rationing scale every fuel alike).  Returns ``{industry: {fuel: ratio}}``;
        pairs with no production, no purchase or no coefficient are left out.
        """
        out: dict[str, dict[str, float]] = {}
        try:
            bought = np.asarray(
                self.ts.current("real_amount_bought_as_intermediate_inputs"), dtype=float
            )
            production = np.asarray(self.ts.current("production"), dtype=float).ravel()
        except Exception:  # noqa: BLE001 - before the first step there is nothing to read
            return out
        if bought.ndim != 2 or bought.size == 0:
            return out
        eff = np.asarray(self.get_effective_intermediate_coefficients(), dtype=float)
        industry_idx = np.asarray(self.states["Industry"])
        for i_code, j_code in pairs:
            if i_code not in industries or j_code not in industries:
                continue
            i, j = industries.index(i_code), industries.index(j_code)
            if j >= bought.shape[1] or j >= eff.shape[1]:
                continue
            firms_i = np.where(industry_idx == i)[0]
            if firms_i.size == 0:
                continue
            prod = production[firms_i]
            tot = float(np.nansum(prod))
            if not np.isfinite(tot) or tot <= 0.0:
                continue
            realised = float(np.nansum(bought[firms_i, j])) / tot
            if not np.isfinite(realised) or realised <= 0.0:
                continue  # nothing bought yet (first step) or a pair the model does not buy
            prodv = eff[firms_i, j]
            ok = np.isfinite(prodv) & (prodv > 0.0) & np.isfinite(prod)
            if not ok.any():
                continue
            written = float(np.sum(prod[ok] / prodv[ok])) / float(np.sum(prod[ok]))
            if not np.isfinite(written) or written <= 0.0 or not np.isfinite(realised):
                continue
            out.setdefault(i_code, {})[j_code] = realised / written
        return out

    def _apply_transition_capital(
        self,
        transition_capital,
        valid_comparable: list[str],
        industries_list: list[str],
        industry_idx: np.ndarray,
        production: np.ndarray,
        *,
        is_anchor: bool,
        reset_multipliers: bool,
    ) -> None:
        """Raise a sector's capital requirement for the equipment that lets it switch fuel.

        Without this, changing the energy mix costs only the fuel price difference, so
        energy demand responds to price far more sharply than any real economy could -- a
        firm cannot burn electricity instead of diesel without first buying the equipment.
        The uplift multiplies the sector's baseline requirement for machinery, electrical
        equipment and construction, so productivity (its reciprocal) is divided by
        ``1 + uplift``.

        A NEGATIVE uplift (the linkage's premium-based switching cost, when the electric
        option is cheaper than the incumbent) raises productivity, i.e. lowers the
        requirement; the composed factor ``1 + uplift`` is kept above 0.05.

        Crucially this needs no new rate rule: the model's existing capital machinery does
        the pacing.  ``compute_target_capital_inputs`` already applies firms' own financial
        constraints and ``limiting_capital_inputs`` already gates production on installed
        capital, so how fast a sector can switch falls out of what it can finance.  A no-op
        when no table is supplied.
        """
        if transition_capital is None or getattr(transition_capital, "empty", True):
            return
        cap_matrix = self.base_capital_inputs_productivity_matrix
        cap_multipliers = self.states.get("capital_tech_multipliers")
        if not hasattr(self, "_link_transition_baseline"):
            self._link_transition_baseline: dict[tuple[str, str], float] = {}

        for i_code in valid_comparable:
            if i_code not in transition_capital.columns:
                continue
            i = industries_list.index(i_code)
            firms_i = np.where(industry_idx == i)[0]
            for j_code in transition_capital.index:
                if j_code not in industries_list:
                    continue
                uplift = float(transition_capital.loc[j_code, i_code])
                # Negative uplifts are allowed (2026-10-28): under the premium-based
                # switching-cost reference a cheaper electric option LOWERS the capital
                # requirement. The composed factor stays strictly positive.
                if not np.isfinite(uplift) or uplift == 0.0 or 1.0 + uplift <= 0.05:
                    continue
                j = industries_list.index(j_code)
                key = (i_code, j_code)
                if is_anchor or key not in self._link_transition_baseline:
                    eff = _weighted_effective_coefficient(
                        cap_matrix[j, i], cap_multipliers, firms_i, j, production
                    )
                    if eff is None or not np.isfinite(eff) or eff <= 0.0:
                        continue
                    self._link_transition_baseline[key] = float(eff)
                baseline_eff = self._link_transition_baseline.get(key)
                if baseline_eff is None or baseline_eff <= 0.0:
                    continue
                cap_matrix[j, i] = baseline_eff / (1.0 + uplift)
                self._linkage_owned_pairs.setdefault("capital_tech_multipliers", set()).add((i, j))
                if reset_multipliers and cap_multipliers is not None:
                    cap_multipliers[firms_i, j] = 1.0

    def get_production_annual(
        self,
        current_year: int,
        sim_start_year: int = 2014,
        steps_per_year: int = 4,
        base_year: int = 2015,
        year_step: int = 5,
    ) -> pd.DataFrame:
        """Return annual production by industry for each completed CIMS period.

        Sums the per-step production over the final year of each completed
        ``year_step``-year block since *base_year* and aggregates from firm to
        industry level.  Returned as a DataFrame so that the CIMS production
        writer can build service-request CSVs without any I/O in the model.

        Args:
            current_year: Calendar year reached by the simulation so far.
            sim_start_year: Calendar year of simulation step 0.
            steps_per_year: Simulation steps per calendar year.
            base_year: First CIMS milestone year; periods start here.
            year_step: Interval (years) between CIMS milestone years.

        Returns:
            DataFrame indexed by milestone year (2020, 2025, ...) with industry
            codes as columns.  Empty if no full period has elapsed yet.
        """
        industries_list = list(self.industries)
        if current_year <= base_year:
            return pd.DataFrame(columns=industries_list)

        production_history = self.ts.historic("production")
        industry_idx = self.states["Industry"]
        n_ind = len(industries_list)

        num_blocks = (current_year - base_year) // year_step
        if num_blocks == 0:
            return pd.DataFrame(columns=industries_list)

        base_offset = (base_year - sim_start_year) * steps_per_year
        years = [base_year + (block + 1) * year_step for block in range(num_blocks)]

        records: dict[int, dict[str, float]] = {}
        for block, year in enumerate(years):
            end_idx = base_offset + (block + 1) * year_step * steps_per_year - 1
            start_idx = end_idx - steps_per_year + 1
            if end_idx >= len(production_history):
                break
            annual = np.zeros(n_ind)
            for t_idx in range(start_idx, end_idx + 1):
                annual += np.bincount(industry_idx, weights=production_history[t_idx], minlength=n_ind)
            records[year] = dict(zip(industries_list, annual))

        return pd.DataFrame.from_dict(records, orient="index")

    def compute_productivity_investment(self) -> np.ndarray:
        """Calculate investment above depreciation replacement.

        Separates total capital investment into:
        1. Replacement investment: covers depreciation to maintain capacity
        2. Net investment: excess that can drive productivity improvements

        Returns:
            np.ndarray: Net investment (productivity investment) for each firm
        """
        # Calculate replacement needs: production × depreciation_matrix
        # We need current good prices for monetary calculation
        # Use previous period prices as current prices aren't available yet in the timestep
        if len(self.ts.price) > 1:
            current_good_prices = self.ts.prev("price")  # Previous period prices
        else:
            current_good_prices = self.ts.current("price")  # Initial prices for

        # Calculate replacement investment needed (in monetary terms)
        production = self.ts.current("production")
        depreciation_matrix = self.base_capital_inputs_depreciation_matrix[:, self.states["Industry"]].T

        # For each firm, calculate total replacement cost across all capital types
        replacement_needs = production[:, None] * depreciation_matrix
        total_replacement_cost = (replacement_needs * current_good_prices[None, :]).sum(axis=1)

        # Actual total investment
        total_investment = self.ts.current("total_capital_inputs_bought_costs")

        # Net investment = productivity investment (cannot be negative)
        productivity_investment = np.maximum(0, total_investment - total_replacement_cost)

        return productivity_investment

    def execute_productivity_investment(self) -> None:
        """Execute planned productivity investment and store the realized amounts.

        This method should be called after production and investment decisions
        are finalized to record the actual productivity investment made.

        """
        # Calculate actual productivity investment (net above replacement)
        executed_investment = self.compute_productivity_investment()

        # Store in time series
        self.ts.executed_productivity_investment.append(executed_investment)

    def _investment_drives_tfp(self) -> bool:
        """Whether realized capital investment is allowed to feed TFP growth.

        Investment-induced TFP is an explicit opt-in tied to the configured
        productivity-investment planner. Under the default
        ``NoProductivityInvestmentPlanner`` ordinary net capital investment must
        NOT enter TFP growth (it already raises capacity via the capital stock),
        so a configured base TFP rate is followed cleanly. Selecting a real
        planner (Simple/Optimal) re-enables the investment-induced channel.
        """
        planner = self.functions.get("productivity_investment_planner")
        return planner is not None and not isinstance(planner, NoProductivityInvestmentPlanner)

    def compute_tfp_growth(self) -> np.ndarray:
        """Calculate TFP growth rates for all firms.

        Uses the configured productivity growth function to compute
        TFP growth based on:
        - Current TFP levels
        - Current production
        - Executed productivity investment (only when a productivity-investment
          planner is active; otherwise held at zero so the base trend is clean)
        - Configuration parameters

        Returns:
            np.ndarray: TFP growth rates for each firm
        """
        # Ordinary net capital investment feeds TFP growth only when a
        # productivity-investment planner is explicitly enabled. With the No-op
        # planner the investment term is held at zero, leaving the configured
        # base growth rate as the sole driver of TFP.
        if not self._investment_drives_tfp():
            productivity_investment = np.zeros_like(self.states["tfp_multiplier"])
        elif len(self.ts.executed_productivity_investment) > 0:
            # Use executed productivity investment if available (from time series),
            productivity_investment = self.ts.current("executed_productivity_investment")
        else:
            # Fallback for initial period or if execute_productivity_investment wasn't called
            productivity_investment = self.compute_productivity_investment()

        # Get configuration parameters, using defaults if not specified
        base_growth = getattr(self.configuration.parameters, "tfp_base_growth_rate", 0.0025)  # 0.25% quarterly
        elasticity = getattr(self.configuration.parameters, "tfp_investment_elasticity", 0.3)

        # Use productivity growth function if available, otherwise use simple growth
        if "productivity_growth" in self.functions:
            return self.functions["productivity_growth"].compute_tfp_growth(
                current_tfp=self.states["tfp_multiplier"],
                production=self.ts.current("production"),
                productivity_investment=productivity_investment,
                base_growth_rate=base_growth,
                investment_elasticity=elasticity,
            )
        else:
            # Simple base growth if no function configured
            return np.full_like(self.states["tfp_multiplier"], base_growth)

    def update_tfp(self, ) -> None:
        """Update TFP multipliers based on computed growth rates.

        Computes TFP growth and updates the tfp_multiplier state variable.
        """
        tfp_growth = self.compute_tfp_growth()
        self.states["tfp_multiplier"] *= 1 + tfp_growth

    def _mask_linkage_owned(self, growth: np.ndarray, multiplier_key: str) -> np.ndarray:
        """Zero technical-coefficient growth on (industry, input) pairs the linkage owns.

        A no-op unless :meth:`link` was called with ``linkage_owns_coefficients=True``,
        and only for pairs the linkage has actually written.

        Args:
            growth: multiplier growth rates, shape (n_firms, n_industries).
            multiplier_key: which multiplier state the growth applies to.

        Returns:
            The growth array with linkage-owned entries set to zero.
        """
        if not getattr(self, "_linkage_owns_coefficients", False):
            return growth
        pairs = getattr(self, "_linkage_owned_pairs", {}).get(multiplier_key)
        if not pairs:
            return growth
        industry_idx = np.asarray(self.states["Industry"])
        masked = np.array(growth, copy=True)
        for i, j in pairs:
            masked[industry_idx == i, j] = 0.0
        return masked

    def update_technical_coefficients(self) -> None:
        """Update technical coefficient multipliers based on computed growth rates.

        Computes technical coefficient growth and updates the intermediate and capital
        tech multiplier state variables based on technical investment.
        """
        if "technical_coefficients_growth" not in self.functions:
            return  # No technical growth configured

        growth_func = self.functions["technical_coefficients_growth"]

        # Get current technical investment (if any)
        if hasattr(self.ts, "planned_technical_investment") and len(self.ts.planned_technical_investment) > 0:
            technical_investment = self.ts.current("planned_technical_investment")
        else:
            # No technical investment yet
            return

        # Use actual base technical coefficients (a_ij matrices)
        base_intermediate_coefficients = self.base_intermediate_inputs_productivity_matrix
        base_capital_coefficients = self.base_capital_inputs_productivity_matrix

        # Update intermediate coefficient multipliers
        intermediate_growth = growth_func.compute_intermediate_multiplier_growth(
            current_multipliers=self.states["intermediate_tech_multipliers"],
            cumulative_improvements=self.states.get(
                "cumulative_intermediate_improvements", np.zeros_like(self.states["intermediate_tech_multipliers"])
            ),
            base_coefficients=base_intermediate_coefficients,
            firm_industries=self.states["Industry"],
            technical_investment=technical_investment,
            production=self.ts.current("production"),
            prices=self.ts.current("price"),  # Use current firm prices as proxy for industry prices
        )

        # Update capital coefficient multipliers
        capital_growth = growth_func.compute_capital_multiplier_growth(
            current_multipliers=self.states["capital_tech_multipliers"],
            cumulative_improvements=self.states.get(
                "cumulative_capital_improvements", np.zeros_like(self.states["capital_tech_multipliers"])
            ),
            base_coefficients=base_capital_coefficients,
            firm_industries=self.states["Industry"],
            technical_investment=technical_investment,
            production=self.ts.current("production"),
            prices=self.ts.current("price"),  # Use current firm prices as proxy for industry prices
        )

        # Coefficients the energy linkage sets are owned by it: CIMS/CER already supply a
        # full intensity path for those (industry, input) pairs, one that embeds the
        # efficiency improvement they assume.  Letting endogenous technical growth also
        # move them double-counts efficiency and makes the linkage's own baseline stale
        # between milestones -- which is what produced the step change measured two
        # quarters after each milestone.  Growth still applies to every unlinked pair.
        intermediate_growth = self._mask_linkage_owned(intermediate_growth, "intermediate_tech_multipliers")
        capital_growth = self._mask_linkage_owned(capital_growth, "capital_tech_multipliers")

        # Apply growth to multipliers
        self.states["intermediate_tech_multipliers"] *= 1 + intermediate_growth
        self.states["capital_tech_multipliers"] *= 1 + capital_growth

        # Update cumulative improvements for diminishing returns
        if "cumulative_intermediate_improvements" not in self.states:
            self.states["cumulative_intermediate_improvements"] = intermediate_growth.copy()
        else:
            self.states["cumulative_intermediate_improvements"] += intermediate_growth

        if "cumulative_capital_improvements" not in self.states:
            self.states["cumulative_capital_improvements"] = capital_growth.copy()
        else:
            self.states["cumulative_capital_improvements"] += capital_growth


def fillna(array: np.ndarray, value: float = 0):
    """Fill NaN values in an array with a specified value.

    Args:
        array (np.ndarray): Input array with potential NaN values.
        value (float, optional): Value to replace NaN. Defaults to 0.

    Returns:
        np.ndarray: Array with NaN values replaced.
    """
    return np.where(np.isnan(array), value, array)
