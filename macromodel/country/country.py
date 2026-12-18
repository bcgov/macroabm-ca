"""Module implementing the country-level economic model.

This module provides the core Country class that integrates all economic agents,
markets, and processes within a single national economy. It orchestrates:

1. Economic Agents:
   - Individuals (workers, consumers)
   - Households (consumption, investment, housing decisions)
   - Firms (production, pricing, employment)
   - Banks (lending, deposit-taking)
   - Government entities (public spending, services)
   - Central bank (monetary policy)

2. Markets:
   - Labor market (employment, wages)
   - Credit market (loans, interest rates)
   - Housing market (property sales, rentals)
   - Goods market (production, consumption)

3. Economic Processes:
   - Production and consumption
   - Price formation and inflation
   - Wage determination
   - Credit creation and allocation
   - Fiscal and monetary policy
   - International trade

The model runs in discrete timesteps (typically quarterly but configurable),
with each iteration updating all agents and markets in sequence according
to their behavioral rules and interactions.
"""

import logging
from copy import deepcopy
from typing import Optional
from enum import Enum

import h5py
import numpy as np
import pandas as pd

from macro_data import SyntheticCountry
from macro_data.readers.emissions.emissions_reader import (
    b06_oil_emission_share,
    emission_factors_for,
    emitting_industries_for,
)
from macromodel.agents.agent import Agent
from macromodel.agents.banks.banks import Banks
from macromodel.agents.central_bank.central_bank import CentralBank
from macromodel.agents.central_government.central_government import CentralGovernment
from macromodel.agents.firms import Firms
from macromodel.agents.government_entities.government_entities import GovernmentEntities
from macromodel.agents.households.households import Households
from macromodel.agents.individuals.individual_properties import ActivityStatus
from macromodel.agents.individuals.individuals import Individuals
from macromodel.configurations import CountryConfiguration
from macromodel.economy.economy import Economy
from macromodel.exchange_rates import ExchangeRates
from macromodel.exogenous.exogenous import Exogenous
from macromodel.markets.credit_market.credit_market import CreditMarket
from macromodel.markets.housing_market.housing_market import HousingMarket
from macromodel.markets.labour_market.labour_market import LabourMarket
from macromodel.policy.output_based_price_system_can import OutputBasedPriceSystemCAN
from macromodel.rest_of_the_world import RestOfTheWorld
from macromodel.util.get_histogram import get_histogram

from macromodel.timestep import Timestep
from macromodel.timeseries import TimeSeries
from macromodel.policy.personal_income_tax import PersonalIncomeTax
from macromodel.policy.personal_income_tax import ProgressiveRate
from macromodel.policy.personal_income_tax import FlatRate
from macromodel.policy.personal_income_tax import PersonalIncomeTaxCredit
from macromodel.policy.consumer_tax import ConsumerTax

from macromodel.policy.state_augmentation import StateAugmentation

# Ceiling on the OBPS per-unit charge, as a multiple of the good's own price.
#
# This is a POLITICAL-ECONOMY bound, not merely a numerical guard.  A carbon charge that
# more than doubled the price of a good would not survive: the pricing regime would be
# changed before firms paid it, so a model that lets the charge run past that point is
# projecting a policy that would not exist.  Capping is the more realistic assumption.
#
# It also happens to make the per-sector normalisation safe.  Dividing the sector's OBPS
# cost by that sector's own production is the economically right per-unit charge, but the
# denominator can approach zero and send the quotient to absurd values (measured:
# 3.18e+07 against prices of order 10).  That was invisible while the charge only informed
# price-setting -- which is multiplied by price_setting_speed_cp = 0 -- but is fatal once
# it feeds realised input costs, where it produced NaNs in goods-market clearing.
#
# The cap is logged when it binds: frequent binding means the denominator is degenerate
# and the sector's production path needs attention, not the cap.
_OBPS_MAX_TAX_PRICE_MULTIPLE = 2.0


def _housing_services_in_household_io(synthetic_country) -> bool:
    """Household housing services (paid + imputed rent) already inside IO household
    consumption of sector L, so GDP must not add housing-market rents a second time.

    Set on the data object by the data build (Clean Build: macro_data/can2022), or, for a
    data file built before the flag existed, by env HOUSING_SERVICES_IN_HOUSEHOLD_IO=1
    (the linkage sets it from config). Default False: GDP unchanged.
    """
    import os
    if bool(getattr(synthetic_country, "housing_services_in_household_io", False)):
        return True
    return os.environ.get("HOUSING_SERVICES_IN_HOUSEHOLD_IO", "").strip().lower() in ("1", "true", "yes")

class Country:
    """A complete national economy with interacting agents and markets.

    This class represents a single country's economy, integrating all economic agents
    (individuals, households, firms, banks, government) and markets (labor, credit,
    housing, goods). It manages their interactions and evolution over time.

    The economy operates in discrete timesteps, with each iteration:
    1. Updating exchange rates and monetary conditions
    2. Running agent-level planning and decision-making
    3. Clearing all markets sequentially
    4. Recording economic outcomes and updating metrics

    The timestep length is configurable (typically quarterly) and determined by
    how the input data is preprocessed (see ICIOReader's yearly_factor parameter).

    Attributes:
        country_name (str): Identifier for the country
        scale (int): Scaling factor for population-based calculations
        individuals (Individuals): Population of individual economic agents
        households (Households): Collection of household units
        firms (Firms): Collection of producing firms
        central_government (CentralGovernment): Fiscal authority
        government_entities (GovernmentEntities): Public sector bodies
        banks (Banks): Commercial banking sector
        central_bank (CentralBank): Monetary authority
        economy (Economy): Aggregate economic metrics and tracking
        labour_market (LabourMarket): Employment matching and wage setting
        credit_market (CreditMarket): Lending and borrowing
        housing_market (HousingMarket): Property sales and rentals
        exchange_rate_usd_to_lcu (float): Exchange rate to USD
        exogenous (Exogenous): External economic conditions
        forecasting_window (int): Periods ahead for forecasting
        assume_zero_growth (bool): Whether to assume no growth
        assume_zero_noise (bool): Whether to assume no random shocks
        configuration (CountryConfiguration): Model parameters
    """

    country_name: str
    scale: int
    individuals: Individuals
    households: Households
    firms: Firms
    central_government: CentralGovernment
    government_entities: GovernmentEntities
    banks: Banks
    central_bank: CentralBank
    economy: Economy
    labour_market: LabourMarket
    credit_market: CreditMarket
    housing_market: HousingMarket
    exchange_rate_usd_to_lcu: float
    exogenous: Exogenous
    forecasting_window: int
    assume_zero_growth: bool
    assume_zero_noise: bool
    configuration: CountryConfiguration


    def __init__(
        self,
        country_name: str,
        scale: int,
        individuals: Individuals,
        households: Households,
        firms: Firms,
        central_government: CentralGovernment,
        government_entities: GovernmentEntities,
        banks: Banks,
        central_bank: CentralBank,
        economy: Economy,
        labour_market: LabourMarket,
        credit_market: CreditMarket,
        housing_market: HousingMarket,
        exogenous: Exogenous,
        running_multiple_countries: bool,
        ts: TimeSeries,
        configuration: CountryConfiguration = CountryConfiguration(),
        forecasting_window: int = 60,
        assume_zero_growth: bool = False,
        assume_zero_noise: bool = False,
        add_emissions: bool = False,
        emission_factors_lcu: Optional[np.ndarray] = None,
        emitting_indices: Optional[np.ndarray] = None,
        b06_oil_emission_share: Optional[float] = None,
        emission_factors_lcu_ch4: Optional[np.ndarray] = None,
        emitting_indices_ch4: Optional[np.ndarray] = None,
        obps: Optional[OutputBasedPriceSystemCAN] = None,
        personal_income_tax: Optional[PersonalIncomeTax] = None,
        consumer_tax: Optional[ConsumerTax] = None,
        donation_augmentation: Optional[StateAugmentation] = None,
    ):
        """Initialize a new country economy.

        Args:
            country_name (str): Country identifier
            scale (int): Population scaling factor
            individuals (Individuals): Individual agents
            households (Households): Household units
            firms (Firms): Producing firms
            central_government (CentralGovernment): Fiscal authority
            government_entities (GovernmentEntities): Public sector
            banks (Banks): Banking sector
            central_bank (CentralBank): Monetary authority
            economy (Economy): Economic tracking
            labour_market (LabourMarket): Employment market
            credit_market (CreditMarket): Lending market
            housing_market (HousingMarket): Property market
            exogenous (Exogenous): External conditions
            running_multiple_countries (bool): If True, part of multi-country sim
            ts (Timeseries): Time series of economic variables
            configuration (CountryConfiguration): Model parameters
            forecasting_window (int): Forecast periods
            assume_zero_growth (bool): If True, assume no growth
            assume_zero_noise (bool): If True, assume no shocks
            add_emissions (bool): If True, track emissions
            emission_factors_lcu (Optional[np.ndarray]): Emission factors
            emitting_indices (Optional[np.ndarray]): Industry indices that emit
            personal_income_tax (Optional[PersonalIncomeTax]): Peronal income tax policy
            consumer_tax (Optional[ConsumerTax]): Consumer tax policy
            donation_augmentation (Optional[StateAugmentation]): Donation state augmentation
        """
        # Parameters
        self.country_name = country_name
        self.scale = scale

        # Agents
        self.individuals = individuals
        self.households = households
        self.firms = firms
        self.central_government = central_government
        self.government_entities = government_entities
        self.banks = banks
        self.central_bank = central_bank

        # The economy
        self.economy = economy

        # Markets
        self.labour_market = labour_market
        self.credit_market = credit_market
        self.housing_market = housing_market

        # Exchange rate
        self.exchange_rate_usd_to_lcu = 1

        # Exogenous data
        self.exogenous = exogenous

        # Configuration
        self.forecasting_window = forecasting_window
        self.assume_zero_growth = assume_zero_growth
        self.assume_zero_noise = assume_zero_noise
        self.running_multiple_countries = running_multiple_countries
        self.housing_services_in_household_io = False

        self.configuration = configuration

        # Emissions
        self.add_emissions = add_emissions
        self.emission_factors_lcu = emission_factors_lcu
        self.emitting_indices = emitting_indices
        self.b06_oil_emission_share = b06_oil_emission_share
        self.emission_factors_lcu_ch4 = emission_factors_lcu_ch4
        self.emitting_indices_ch4 = emitting_indices_ch4
        self.use_emission_multiplier = self.configuration.use_emission_multiplier

        self.obps = obps
        self.use_obps_reg = self.configuration.use_obps_reg
        self.extra_marginal_taxes_firm = np.zeros(self.firms.n_industries)
        # Exogenous OBPS sequestration wedge; see set_emissions_capture.
        self._emissions_capture: dict[int, float] | None = None

        # Taxation
        self.use_extended_PIT = self.configuration.use_extended_PIT
        self.use_extended_consumption_tax = self.configuration.use_extended_consumption_tax
        self.personal_income_tax = personal_income_tax
        self.consumer_tax = consumer_tax

        # Fin data
        self.donation_augmentation = donation_augmentation

        # Timeseries
        self.ts = ts

    @classmethod
    def from_pickled_country(
        cls,
        synthetic_country: SyntheticCountry,
        country_configuration: CountryConfiguration,
        exchange_rates: ExchangeRates,
        country_name: str,
        all_country_names: list[str],
        industries: list[str],
        initial_year: int,
        t_max: int,
        running_multiple_countries: bool,
        emission_factors_usd: np.ndarray,
    ) -> "Country":
        """Create a Country instance from preprocessed synthetic data.

        This factory method constructs a complete country economy from preprocessed
        data, initializing all agents and markets with calibrated starting conditions.

        Args:
            synthetic_country (SyntheticCountry): Preprocessed country data
            country_configuration (CountryConfiguration): Model parameters
            exchange_rates (ExchangeRates): Exchange rate dynamics
            country_name (str): Country identifier
            all_country_names (list[str]): All countries in simulation
            industries (list[str]): Industry sectors
            initial_year (int): Starting year
            t_max (int): Maximum simulation periods
            running_multiple_countries (bool): If True, part of multi-country sim
            emission_factors_usd (np.ndarray): Emission factors in USD

        Returns:
            Country: Initialized country economy
        """          
        scale = synthetic_country.scale

        # Scheme-aware emitting sectors: the legacy 43-code split or the OECD-50
        # (2022 base) B05/B06/C19 with the value-weighted merged oil-and-gas factor.
        emission_industries = (
            emitting_industries_for(list(industries))
            if synthetic_country.emission_factors is not None
            else None
        )
        add_emissions = emission_industries is not None

        if add_emissions:
            emitting_indices = np.array([list(industries).index(industry) for industry in emission_industries])
            emission_factors_lcu = emission_factors_for(
                emission_industries, synthetic_country.emission_factors.emissions_array
            )
            _b06_share = (
                b06_oil_emission_share(synthetic_country.emission_factors.emissions_array)
                if len(emission_industries) == 3
                else None
            )
        else:
            emitting_indices = None
            emission_factors_lcu = None
            _b06_share = None

        if synthetic_country.emission_factors_ch4 is not None:
            _ch4 = synthetic_country.emission_factors_ch4
            emission_factors_lcu_ch4 = np.asarray(_ch4.emission_factors, dtype=float)
            emitting_indices_ch4 = _ch4.emitting_indices
            if not getattr(_ch4, "annualised", False):
                # Pickles built before 2026-10-28 divided annual inventory methane by ONE
                # period's production, so their factors are periods-per-year too large.
                _months = float(getattr(synthetic_country, "time_unit", None) or 3.0)
                _ppy = 12.0 / _months
                emission_factors_lcu_ch4 = emission_factors_lcu_ch4 / _ppy
                logging.warning(
                    "CH4 factors in the pickled %s data are on a per-period production "
                    "denominator; rescaled by 1/%.0f to annual (rebuild the pickle to "
                    "silence this).", country_name, _ppy)
        else:
            emission_factors_lcu_ch4 = None
            emitting_indices_ch4 = None

        n_industries = len(industries)

        synthetic_population = synthetic_country.population
        individuals = Individuals.from_pickled_agent(
            synthetic_population=synthetic_population,
            configuration=country_configuration.individuals,
            country_name=country_name,
            all_country_names=all_country_names,
            n_industries=n_industries,
            scale=scale,
        )
        
        # populate individual states from /raw_data_FIN
        # TODO: .\raw_data_FIN\donations\donation_distribution.csv needs to be built from real data (currently it is dummy)
        # TODO: follow the template from ProgressiveRate.from_pickled_class() to compartmentalize this code
        if (
            country_configuration.use_extended_PIT 
            and synthetic_country.donations.data is not None 
            and country_name == 'CAN_BC'    # only worth running for BC
        ):

            donation_data = synthetic_country.donations.data
            donation_data_country = donation_data[(donation_data['jurisdiction'] == country_name)]
            donation_data_country_year = donation_data_country.loc[[initial_year]]
            
            donation_augmentation = StateAugmentation(name="Donation",data=donation_data_country_year)
        else:
            donation_augmentation = None

        if country_configuration.use_extended_consumption_tax:
            unsupported = ['CAN_YT', 'CAN_NT', 'CAN_NU']
            if country_name in unsupported:
                country_name_filtered = 'CAN_PE'    # TODO: Fix - Temporarily chose a small province - just for testing purposes
            else:
                country_name_filtered = country_name

            consumer_tax = ConsumerTax.from_pickled_class(
                country_name=country_name_filtered,
                scale=scale,
                increments_per_year=int(12/country_configuration.time_unit),
                initial_year=initial_year,
                use_PST=country_configuration.use_PST,
                sythetic_consumer_tax_rates=synthetic_country.consumer_tax_rates.data,
            )
        else:
            consumer_tax = None
        
        initial_consumption_by_industry = synthetic_country.industry_data["industry_vectors"][
            "Household Consumption in LCU"
        ]
        emission_fractions = synthetic_country.emission_fractions

        households = Households.from_pickled_agent(
            synthetic_population=synthetic_population,
            synthetic_country=synthetic_country,
            configuration=country_configuration.households,
            country_name=country_name,
            all_country_names=all_country_names,
            industries=industries,
            initial_consumption_by_industry=initial_consumption_by_industry,
            value_added_tax=synthetic_country.tax_data.value_added_tax,
            scale=scale,
            add_emissions=add_emissions,
            emission_fractions=emission_fractions,
            consumer_tax=consumer_tax,
        )

        average_initial_price = synthetic_country.industry_data["industry_vectors"]["Average Initial Price"].values
        firm_exo_prices = synthetic_country.firm_exo_prices
        if firm_exo_prices is not None:
            firm_exo_prices.initial_year = initial_year
            firm_exo_prices.initial_model_prices = average_initial_price
        firms = Firms.from_pickled_agent(
            synthetic_firms=synthetic_country.firms,
            configuration=country_configuration.firms,
            country_name=country_name,
            all_country_names=all_country_names,
            goods_criticality_matrix=synthetic_country.goods_criticality_matrix,
            average_initial_price=average_initial_price,
            industries=industries,
            add_emissions=add_emissions,
            emission_fractions=emission_fractions,
            firm_exo_prices=firm_exo_prices,
        )

        taxes_less_subsidies = synthetic_country.industry_data["industry_vectors"]["Taxes Less Subsidies Rates"].values

        n_unemployed = (individuals.states["Activity Status"] == ActivityStatus.UNEMPLOYED).sum()

        central_government = CentralGovernment.from_pickled_agent(
            synthetic_central_government=synthetic_country.central_government,
            configuration=country_configuration.central_government,
            country_name=country_name,
            all_country_names=all_country_names,
            taxes_net_subsidies=taxes_less_subsidies,
            number_of_unemployed_individuals=n_unemployed,
            tax_data=synthetic_country.tax_data,
            n_industries=n_industries,
            consumer_tax=consumer_tax,
        )

        government_entities = GovernmentEntities.from_pickled_agent(
            synthetic_government_entities=synthetic_country.government_entities,
            configuration=country_configuration.government_entities,
            country_name=country_name,
            all_country_names=all_country_names,
            n_industries=n_industries,
            add_emissions=add_emissions,
            emission_factors_lcu=emission_factors_lcu,
            emitting_indices=emitting_indices,
        )

        banks = Banks.from_pickled_agent(
            synthetic_banks=synthetic_country.banks,
            configuration=country_configuration.banks,
            policy_rate_markup=synthetic_country.policy_rate_markup,
            country_name=country_name,
            all_country_names=all_country_names,
            n_industries=n_industries,
            scale=scale,
        )

        central_bank = CentralBank.from_pickled_agent(
            synthetic_central_bank=synthetic_country.central_bank,
            configuration=country_configuration.central_bank,
            country_name=country_name,
            all_country_names=all_country_names,
            n_industries=n_industries,
        )

        exogenous = Exogenous.from_pickled_agent(
            synthetic_country=synthetic_country,
            exchange_rates=exchange_rates,
            country_name=country_name,
            initial_year=initial_year,
            t_max=t_max,
        )

        economy = Economy.from_agents(
            country_name=country_name,
            all_country_names=all_country_names,
            economy_configuration=country_configuration.economy,
            individuals=individuals,
            firms=firms,
            central_government=central_government,
            government_entities=government_entities,
            households=households,
            industry_vectors=synthetic_country.industry_data["industry_vectors"],
            housing_services_in_household_io=_housing_services_in_household_io(synthetic_country),
            exogenous=exogenous,
        )

        labour_market = LabourMarket.from_agents(
            individuals=individuals,
            labour_market_configuration=country_configuration.labour_market,
            country_name=country_name,
            n_industries=n_industries,
        )

        credit_market = CreditMarket.from_pickled_market(
            synthetic_credit_market=synthetic_country.credit_market,
            credit_market_configuration=country_configuration.credit_market,
            country_name=country_name,
        )

        housing_market = HousingMarket.from_pickled_market(
            synthetic_housing_market=synthetic_country.housing_market,
            housing_market_configuration=country_configuration.housing_market,
            country_name=country_name,
            scale=scale,
        )

        if country_configuration.use_extended_PIT:
            unsupported = ['CAN_YT', 'CAN_NT', 'CAN_NU']
            if country_name in unsupported:
                country_name_filtered = 'CAN_PE'    # TODO: Fix - Temporarily chose a small province - just for testing purposes
            else:
                country_name_filtered = country_name
            personal_income_tax = ProgressiveRate.from_pickled_class(
                country_name=country_name_filtered,
                scale=scale,
                increments_per_year=int(12/country_configuration.time_unit),
                initial_year=initial_year,
                synthetic_brackets=synthetic_country.personal_income_tax_brackets.brackets,
                sythetic_nonrefundable_credits=synthetic_country.personal_income_tax_nonrefundable_credits.nonrefundable_credits,
            )
        else:
            personal_income_tax = None

        if country_configuration.use_extended_PIT:
            ts = TimeSeries(
                personal_income_tax_thresholds=np.array(personal_income_tax.get_thresholds()),
                personal_income_tax_rates=np.array(personal_income_tax.get_rates()),
            )
        else:
            ts = None

        obps = None
        if add_emissions and country_configuration.use_obps_reg:
            # obps_data may be None: the raw-data OBPS tables are no longer required.
            # The linkage's policy prehook writes the price schedule and benchmark
            # table from the policies database before the first charge.
            obps = OutputBasedPriceSystemCAN(
                country_name=country_name,
                industries=list(industries),
                obps_data=getattr(synthetic_country, "obps_data", None),
                initial_year=initial_year,
            )

        firms._industry_names = list(industries)  # needed by the PMD hook
        instance = cls(
            country_name=country_name,
            scale=scale,
            individuals=individuals,
            households=households,
            firms=firms,
            central_government=central_government,
            government_entities=government_entities,
            banks=banks,
            central_bank=central_bank,
            economy=economy,
            labour_market=labour_market,
            credit_market=credit_market,
            housing_market=housing_market,
            exogenous=exogenous,
            forecasting_window=country_configuration.forecasting_window,
            assume_zero_growth=country_configuration.assume_zero_growth,
            assume_zero_noise=country_configuration.assume_zero_noise,
            running_multiple_countries=running_multiple_countries,
            ts=ts,
            configuration=country_configuration,
            add_emissions=add_emissions,
            emission_factors_lcu=emission_factors_lcu,
            emitting_indices=emitting_indices,
            b06_oil_emission_share=_b06_share,
            emission_factors_lcu_ch4=emission_factors_lcu_ch4,
            emitting_indices_ch4=emitting_indices_ch4,
            obps=obps,
            personal_income_tax=personal_income_tax,
            consumer_tax=consumer_tax,
            donation_augmentation=donation_augmentation,
        )
        # Housing services already inside IO household consumption of L -> rents not added to GDP again.
        instance.housing_services_in_household_io = _housing_services_in_household_io(synthetic_country)
        return instance

    def reset(self, configuration: CountryConfiguration) -> None:
        """Reset the country economy to its initial state.

        Resets all agents, markets, and state variables to their initial conditions,
        optionally with new configuration parameters.

        Args:
            configuration (CountryConfiguration): New model parameters
        """
        self.forecasting_window = configuration.forecasting_window
        self.assume_zero_growth = configuration.assume_zero_growth
        self.assume_zero_noise = configuration.assume_zero_noise

        self.individuals.reset(configuration=configuration.individuals)
        self.households.reset(configuration=configuration.households)
        self.firms.reset(configuration=configuration.firms)
        self.central_government.reset(configuration=configuration.central_government)
        self.government_entities.reset(configuration=configuration.government_entities)
        self.banks.reset(configuration=configuration.banks)
        self.central_bank.reset(configuration=configuration.central_bank)

        self.economy.reset(configuration=configuration.economy)

        self.labour_market.reset(configuration=configuration.labour_market)
        self.credit_market.reset(configuration=configuration.credit_market)
        self.housing_market.reset(configuration=configuration.housing_market)

        self.exogenous.reset()

        self.configuration = deepcopy(configuration)

    def initialisation_phase(self, exchange_rate_usd_to_lcu: float) -> None:
        """Initialize the monthly economic cycle.

        Sets up the initial conditions for the current timestep, including
        exchange rates and firm counts.

        Args:
            exchange_rate_usd_to_lcu (float): Current exchange rate to USD
        """
        self.exchange_rate_usd_to_lcu = exchange_rate_usd_to_lcu
        self.firms.update_number_of_firms()

    def estimation_phase(self) -> None:
        """Run economic forecasting and estimation.

        Updates agent expectations about growth, inflation, and other key
        economic variables used in decision-making.
        """
        self.economy.set_estimates(
            exogenous_growth=self.exogenous.national_accounts_before["Real Gross Output (Growth)"].values,
            exogenous_inflation=self.exogenous.inflation_before,
            exogenous_hpi_growth=self.exogenous.house_price_index_before,
            exogenous_ppi_inflation_during=self.exogenous.national_accounts_during["PPI (Growth)"].values.flatten(),
            exogenous_cpi_inflation_during=self.exogenous.national_accounts_during["CPI (Growth)"].values.flatten(),
            exogenous_growth_during=self.exogenous.national_accounts_during[
                "Real Gross Output (Growth)"
            ].values.flatten(),
            forecasting_window=self.forecasting_window,
            assume_zero_growth=self.assume_zero_growth,
            assume_zero_noise=self.assume_zero_noise,
        )
        self.firms.set_estimates(
            previous_average_good_prices=self.economy.ts.current("good_prices"),
            current_estimated_growth=self.economy.ts.current("estimated_growth")[0],
        )

    def target_setting_phase(self) -> None:
        """Set agent-level targets and plans.

        Updates production targets, wage offers, and reservation wages based
        on current conditions and expectations.
        """
        # Firms set production targets
        self.firms.set_targets(
            bank_overdraft_rate_on_firm_deposits=self.banks.ts.current("overdraft_rate_on_firm_deposits"),
            estimated_growth=self.economy.ts.current("estimated_growth")[0],
            estimated_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            current_good_prices=self.economy.ts.current("good_prices"),
        )

        # Changes in labour productivity
        self.firms.ts.wage_tightness_markup.append(self.firms.compute_wages_markup())

        # Firms determine the wages they're willing to pay new employees
        
        # self.firms.states["offered_wage_function"] = self.firms.compute_offered_wage_function(
        #     corresponding_firm=self.individuals.states["Corresponding Firm ID"],
        #     current_individual_labour_inputs=self.individuals.ts.current("labour_inputs"),
        #     previous_employee_income=self.individuals.ts.current("employee_income"),
        #     unemployment_benefits_by_individual=self.central_government.ts.current(
        #         "unemployment_benefits_by_individual"
        #     )[0],
        #     income_taxes=self.central_government.states["Income Tax"],
        #     employee_social_insurance_tax=self.central_government.states["Employee Social Insurance Tax"],
        #     employer_social_insurance_tax=self.central_government.states["Employer Social Insurance Tax"],
        # )

        # Individuals set reservation wages
        self.individuals.ts.reservation_wages.append(
            self.individuals.compute_reservation_wages(
                unemployment_benefits_by_individual=self.central_government.ts.current(
                    "unemployment_benefits_by_individual"
                )[0],
            )
        )

    def set_emissions_capture(self, capture_by_industry: "dict[int, float] | None") -> None:
        """Set an exogenous CO2e capture wedge for the OBPS (tonnes per PERIOD).

        Represents a sequestration program (e.g. Pathways CCS) whose captured
        tonnes reduce the emissions the OBPS charges the sector for. The wedge
        lives only in the OBPS cost expression: the emissions time series, the
        reference-window baseline and the coverage threshold all stay gross --
        see ``OutputBasedPriceSystemCAN.compute_obps``.

        Args:
            capture_by_industry: {industry index: tonnes CO2e captured per
                simulation period (quarter)}, or None to clear the wedge.
        """
        self._emissions_capture = dict(capture_by_industry) if capture_by_industry else None

    @property
    def obps_charge_mode(self) -> str:
        # getattr: configurations pickled before the field existed.
        return str(getattr(self.configuration, "obps_charge_mode", "markup") or "markup").lower()

    def _obps_emission_inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Current-period CO2e (+CH4) input and capital emissions and the exogenous
        capture wedge, per industry, as the OBPS consumes them."""
        input_em_ch4 = self.firms.ts.current("inputs_emissions_ch4")
        if input_em_ch4 is None:
            input_em_ch4 = np.zeros_like(self.firms.ts.current("inputs_emissions"))
        capital_em_ch4 = self.firms.ts.current("capital_emissions_ch4")
        if capital_em_ch4 is None:
            capital_em_ch4 = np.zeros_like(self.firms.ts.current("capital_emissions"))
        # getattr: checkpoints saved before the capture wedge existed have no
        # _emissions_capture attribute (the pre-obps_data shim precedent).
        capture = getattr(self, "_emissions_capture", None)
        sequestered = None
        if capture:
            sequestered = np.zeros(self.firms.n_industries)
            for _idx, _tonnes in capture.items():
                sequestered[int(_idx)] = float(_tonnes)
        return (self.firms.ts.current("inputs_emissions") + input_em_ch4,
                self.firms.ts.current("capital_emissions") + capital_em_ch4,
                sequestered)

    def obps_cash_charge_by_firm(self) -> np.ndarray:
        """The period's OBPS charge as a production tax on the emitting firms.

        Uses the period's REALISED emissions (C3) and production (C1): the charge per
        industry is allocated to that industry's firms by their production share.
        Positive = paid, negative = rebate. Recorded per industry on
        ``obps_cash_by_industry`` for reporting.
        """
        n_ind = self.firms.n_industries
        self.obps_cash_by_industry = np.zeros(n_ind)
        if not (self.use_obps_reg and self.obps is not None and self.obps_charge_mode == "cash"):
            return np.zeros(len(self.firms.states["Industry"]))
        input_em, capital_em, sequestered = self._obps_emission_inputs()
        production = np.asarray(self.firms.ts.current("production"), dtype=float)
        cost = self.obps.compute_charge(production, input_em, capital_em, sequestered)
        self.obps_cash_by_industry = cost
        ind = np.asarray(self.firms.states["Industry"])
        ind_prod = np.bincount(ind, weights=production, minlength=n_ind)
        share = np.divide(production, ind_prod[ind], out=np.zeros_like(production),
                          where=ind_prod[ind] > 0)
        return cost[ind] * share

    def update_extra_taxes(self, record_obps_reference: bool = True) -> None:
        """Compute extra marginal taxes for firms from active policy instruments.

        Currently supports the Output-Based Pricing System (OBPS). The sectoral
        tax cost is divided by production to obtain a per-unit marginal cost that
        is added to the sector average price seen by firms during price-setting
        and input-demand calculations.

        Args:
            record_obps_reference: If True, accumulate 2017–2019 reference
                emission data (should be True only in the planning phase).
        """
        self.extra_marginal_taxes_firm = np.zeros(self.firms.n_industries)

        if self.use_obps_reg and self.obps is None:
            logging.warning(
                "use_obps_reg is True for %s but no OBPS object is set — OBPS has no effect.",
                self.country_name,
            )

        if self.use_obps_reg and self.obps is not None:
            input_em, capital_em, sequestered = self._obps_emission_inputs()
            sectoral_tax = self.obps.compute_obps(
                use_obps_reg=self.use_obps_reg,
                record_obps_reference=record_obps_reference,
                production=self.firms.ts.current("production"),
                input_em=input_em,
                capital_em=capital_em,
                initial_production=self.firms.ts.initial("production"),
                sequestered=sequestered,
            )
            if self.obps_charge_mode == "cash":
                # The charge is levied as a production tax on the emitting firms at
                # the end of the period (see update_firm_financials); buyers see no
                # markup.
                return
            self.extra_marginal_taxes_firm = np.divide(
                sectoral_tax,
                self.firms.ts.current("production"),
                out=np.zeros_like(sectoral_tax),
                where=self.firms.ts.current("production") != 0,
            )
            # A negative rebate cannot bring the effective sector price below zero.
            self.extra_marginal_taxes_firm = np.maximum(
                -self.economy.ts.current("good_prices"),
                self.extra_marginal_taxes_firm,
            )

            # Ceiling on the positive side (see _OBPS_MAX_TAX_PRICE_MULTIPLE).  Logged
            # rather than applied silently: if this binds often, the denominator is
            # degenerate and the sector's production path needs looking at, not the cap.
            _prices = np.asarray(self.economy.ts.current("good_prices"), dtype=float)
            _cap = _OBPS_MAX_TAX_PRICE_MULTIPLE * np.abs(_prices)
            _n_capped = int((self.extra_marginal_taxes_firm > _cap).sum())
            if _n_capped:
                logging.warning(
                    "OBPS (%s): per-unit charge capped at %.1fx price for %d sector(s); "
                    "max uncapped %.4g vs cap %.4g.",
                    self.country_name, _OBPS_MAX_TAX_PRICE_MULTIPLE, _n_capped,
                    float(np.max(self.extra_marginal_taxes_firm)), float(np.max(_cap)),
                )
            self.extra_marginal_taxes_firm = np.minimum(self.extra_marginal_taxes_firm, _cap)

    def clear_labour_market(self) -> None:
        """Execute labor market clearing.

        Matches job seekers with vacancies and determines employment
        and wages through the labor market mechanism.
        """
        logging.info("Clearing labour market for %s", self.country_name)
        labour_costs = self.labour_market.clear(
            firms=self.firms,
            households=self.households,
            individuals=self.individuals,
        )
        self.firms.ts.labour_costs.append(labour_costs)

    def update_planning_metrics(self, timestep: Timestep) -> None:
        """Update forward-looking economic indicators.

        Computes expected profits, asset values, benefits, and other metrics
        used by agents in their planning decisions.
        """
        if self.add_emissions:
            self.update_extra_taxes(record_obps_reference=True)

        # Firms estimate profits
        self.firms.ts.expected_profits.append(
            self.firms.compute_estimated_profits(
                estimated_growth=self.economy.ts.current("estimated_growth")[0],
                estimated_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            )
        )

        # Banks estimate profits
        self.banks.ts.expected_profits.append(
            self.banks.compute_estimated_profits(
                estimated_growth=self.economy.ts.current("estimated_growth")[0],
                estimated_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            )
        )

        # Firms compute the expected value of its capital stock
        self.firms.ts.expected_capital_inputs_stock_value.append(
            self.firms.compute_expected_capital_inputs_stock_value(
                current_good_prices=self.economy.ts.current("good_prices"),
                estimated_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )

        # The central government updates unemployment benefits paid to individuals and social transfers to households
        self.central_government.update_benefits(
            historic_ppi_inflation=self.economy.ts.historic("ppi_inflation"),
            exogenous_ppi_inflation=self.exogenous.inflation_before["PPI Inflation"].values,
            current_estimated_ppi_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            current_unemployment_rate=self.economy.ts.current("unemployment_rate")[0],
            current_estimated_growth=self.economy.ts.current("estimated_growth")[0],
        )

        # Individuals update their income from unemployment benefits
        incomes_unemployement_tuple = self.central_government.distribute_unemployment_benefits_to_individuals(
            current_individual_activity_status=self.individuals.states["Activity Status"],
            use_extended_PIT=self.use_extended_PIT,
            personal_income_tax_policy=self.personal_income_tax,
        )
        unemployment_benefits_net, personal_income_tax_paid_unemployment = incomes_unemployement_tuple
        self.individuals.ts.income_from_unemployment_benefits.append(unemployment_benefits_net)
        if self.use_extended_PIT:
            self.individuals.ts.personal_income_tax_paid_unemployment.append(personal_income_tax_paid_unemployment)

        # Individual labour inputs
        self.individuals.ts.labour_inputs.append(self.individuals.compute_labour_inputs())

        # Central bank policy rate
        self.central_bank.ts.policy_rate.append(
            [
                self.central_bank.compute_rate(
                    inflation=self.economy.ts.current("ppi_inflation")[0],
                    growth=self.economy.ts.current("total_growth")[0],
                )
            ]
        )

        # Number of employees for each firm
        self.firms.ts.number_of_employees.append(
            self.firms.compute_n_employees(
                corresponding_firm=self.individuals.states["Corresponding Firm ID"],
            )
        )
        self.firms.ts.number_of_employees_histogram.append(
            get_histogram(self.firms.ts.current("number_of_employees"), None)
        )
        self.firms.ts.output_by_employee_histogram.append(
            get_histogram(
                self.firms.ts.current("production") / self.firms.ts.current("number_of_employees"),
                None,
            )
        )

        # Firm labour inputs
        labour_inputs_from_employees = self.firms.compute_labour_inputs(
            corresponding_firm=self.individuals.states["Corresponding Firm ID"],
            current_labour_inputs=self.individuals.ts.current("labour_inputs"),
        )

        # Firm wages
        incomes_employement_tuple = self.firms.set_employee_income(
            corresponding_firm=self.individuals.states["Corresponding Firm ID"],
            current_individual_labour_inputs=self.individuals.ts.current("labour_inputs"),
            current_individual_stating_new_job=self.individuals.states["Started New Job"],
            current_employee_income=self.individuals.ts.current("employee_income"),
            current_individual_offered_wage=self.individuals.states["Offered Wage of Accepted Job"],
            labour_inputs_from_employees=labour_inputs_from_employees,
            estimated_ppi_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            income_taxes=self.central_government.states["Income Tax"],
            employee_social_insurance_tax=self.central_government.states["Employee Social Insurance Tax"],
            employer_social_insurance_tax=self.central_government.states["Employer Social Insurance Tax"],
            use_extended_PIT=self.use_extended_PIT,
            personal_income_tax_policy=self.personal_income_tax,
        )
        employee_income_net, employee_income_gross, personal_income_tax_paid_employment = incomes_employement_tuple
        
        self.individuals.ts.employee_income.append(employee_income_net)
        if self.use_extended_PIT:
            self.individuals.ts.employee_income_gross.append(employee_income_gross)
            self.individuals.ts.personal_income_tax_paid_employment.append(personal_income_tax_paid_employment)
        
        self.individuals.ts.employee_income_histogram.append(
            get_histogram(self.individuals.ts.current("employee_income"), self.scale)
        )

        # Update TFP before production (only if TFP growth is configured)
        if not self.assume_zero_growth:
            self.firms.update_tfp()
            # Update technical coefficient multipliers
            self.firms.update_technical_coefficients()

        # Firm production
        if self.assume_zero_growth:
            self.firms.ts.production.append(self.firms.ts.initial("production"))
        else:
            self.firms.ts.production.append(self.firms.compute_production())
        self.firms.ts.production_histogram.append(get_histogram(self.firms.ts.current("production"), None))

        # Firm prices
        if not self.assume_zero_growth:
            self.firms.ts.price.append(
                self.firms.compute_price(
                    current_estimated_ppi_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
                    previous_average_good_prices=self.economy.ts.current("good_prices"),
                    ppi_during=self.exogenous.national_accounts_during["PPI (Value)"].values.flatten(),
                    extra_marginal_taxes=self.extra_marginal_taxes_firm,
                )
            )

        # Firm demand for goods
        self.firms.ts.unconstrained_target_intermediate_inputs.append(
            self.firms.compute_unconstrained_demand_for_intermediate_inputs(
                good_prices=self.economy.ts.current("good_prices"),
                extra_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.unconstrained_target_intermediate_inputs_costs.append(
            self.firms.compute_unconstrained_demand_for_intermediate_inputs_value(
                current_good_prices=self.economy.ts.current("good_prices"),
            )
        )
        self.firms.ts.unconstrained_target_capital_inputs.append(
            self.firms.compute_unconstrained_demand_for_capital_inputs(
                good_prices=self.economy.ts.current("good_prices"),
                extra_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.unconstrained_target_capital_inputs_costs.append(
            self.firms.compute_unconstrained_demand_for_capital_inputs_value(
                current_good_prices=self.economy.ts.current("good_prices"),
            )
        )

        # Household income components that are CURRENTLY taxed (eg expected_income_social_transfers and income_rental)
        self.households.ts.expected_income_social_transfers.append(
            self.households.compute_expected_social_transfer_income(
                total_other_social_transfers=self.central_government.ts.current("total_other_benefits")[0],
                cpi=self.economy.ts.current("cpi")[0],
                expected_inflation=self.economy.ts.current("estimated_cpi_inflation")[0],
            )
        )
        self.households.ts.income_rental.append(
            self.households.compute_rental_income(
                housing_data=self.housing_market.states["properties"],
                income_taxes=self.central_government.states["Income Tax"],      # TODO: updated for brackets
            )
        )
        self.households.ts.total_income_rental.append([self.households.ts.current("income_rental").sum()])
        self.households.ts.expected_income_financial_assets.append(
            self.households.compute_expected_income_from_financial_assets()
        )

        ###
        ### Calculate taxes after incomes 
        ###
        if self.use_extended_PIT:      
            # Calculate personal income taxes paid upfront from all income streams
            personal_income_tax_paid = (
                self.individuals.ts.current("personal_income_tax_paid_employment")
                + self.individuals.ts.current("personal_income_tax_paid_unemployment")
                # + self.individuals.ts.current("personal_income_tax_paid_rent")        # TODO: implement once market working
                # + self.individuals.ts.current("personal_income_tax_paid_investment")  # TODO: implement once market working
            )
            self.individuals.ts.personal_income_tax_paid.append(personal_income_tax_paid)

            # Calculate taxable incomes
            self.personal_income_tax.compute_taxable_income(
                individuals=self.individuals,
                households=self.households,
            )

            # Calculate annual tax values
            annual_taxable_income = np.zeros(self.individuals.n_individuals)
            annual_personal_income_tax_paid = np.zeros(self.individuals.n_individuals)
            if timestep.month != 10:                                # Estimate annual_personal_income_tax_paid
                annual_personal_income_tax_paid = (
                    self.individuals.ts.current("personal_income_tax_paid") * self.personal_income_tax.increments_per_year
                )
                annual_taxable_income = (
                    self.individuals.ts.current("taxable_income") * self.personal_income_tax.increments_per_year
                )
            else:                                                   # Calculate actual annual_personal_income_tax_paid
                t = len(self.individuals.ts.employee_income) - 1    # current timestep index
                for i in range(self.individuals.n_individuals):
                    for s in range(self.personal_income_tax.increments_per_year):
                        # calculate taxes already paid for the year
                        annual_personal_income_tax_paid[i] += self.individuals.ts.personal_income_tax_paid[t - s][i]
        
                        # calculate actual annual earnings
                        annual_taxable_income[i] += self.individuals.ts.taxable_income[t - s][i]  

            # Temporary TODO: fix for dynamic number of credits
            self.individuals.ts.personal_income_tax_credit_cost_personal.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_age.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_spouse.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_dependant.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_reduction.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_donation.append(np.zeros(self.individuals.n_individuals))

            # Calculate taxes owed and reconcile
            # NOTE: - Assumes that agents put aside money every timestep to cover taxes  
            #         allowing annual_tax_owed[i] - annual_personal_income_tax_paid[i] to be assessed.
            #       - Reconciling only annually caused larger periodic spikes in income causing behavioural issues
            self.personal_income_tax.compute_personal_income_tax_owed(
                annual_taxable_income=annual_taxable_income,
                annual_personal_income_tax_paid=annual_personal_income_tax_paid,
                individuals=self.individuals,
                households=self.households,
            )

            # Store policy timeseries    NOTE: append value must be a single element or a 1D list (ie self.personal_income_tax.get_brackets() would NOT work)
            self.ts.personal_income_tax_thresholds.append(self.personal_income_tax.get_thresholds())
            self.ts.personal_income_tax_rates.append(self.personal_income_tax.get_rates())

            debug = False
            if debug:
                # NOTE: these should be the equal
                a = (
                    np.sum(self.individuals.ts.current("personal_income_tax_paid")) 
                    + np.sum(self.individuals.ts.current("personal_income_tax_adjustment"))
                )
                b = np.sum(self.individuals.ts.current("personal_income_tax_owed"))
                print(f"\t{self.country_name}:")
                print(f"\t\ttotal(personal_income_tax_paid + personal_income_tax_adjustment): ${a:,.2f}")
                print(f"\t\ttotal(personal_income_tax_owed): ${b:,.2f}")
                percent_difference = (np.abs(a - b) / ((a + b) / 2) * 100)
                print(f"\t\tpercent_difference: {percent_difference:.2f}%")
        else:
            # Zero out new timeseries when taxation policies are not in use
            self.individuals.ts.personal_income_tax_paid.append(np.zeros(self.individuals.n_individuals))

            # temporary ts for credits
            self.individuals.ts.personal_income_tax_credit_cost_personal.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_age.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_spouse.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_dependant.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_reduction.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_credit_cost_donation.append(np.zeros(self.individuals.n_individuals))
            
            # from personal_income_tax.compute_taxable_income()
            self.individuals.ts.taxable_income.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.taxable_income_employment.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.taxable_income_unemployment.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.taxable_income_rental.append(np.zeros(self.individuals.n_individuals))

            # from personal_income_tax.compute_personal_income_tax_owed()
            self.individuals.ts.personal_income_tax_owed.append(np.zeros(self.individuals.n_individuals))
            self.individuals.ts.personal_income_tax_adjustment.append(np.zeros(self.individuals.n_individuals))

        # Reorder so that taxes are downstream of overall income calculations
        # (individual expected income & household employment income)

        # Individual expected income
        self.individuals.ts.expected_income.append(
            self.individuals.compute_expected_income(
                expected_firm_profits=self.firms.ts.current("expected_profits"),
                expected_bank_profits=self.banks.ts.current("expected_profits"),
                cpi=self.economy.ts.current("cpi")[0],
                wage_cpi=self.wage_price_index(),
                expected_inflation=self.economy.ts.current("estimated_cpi_inflation")[0],
                income_taxes=self.central_government.states["Income Tax"],
                tau_firm=self.central_government.states["Profit Tax"],
                use_extended_PIT=self.use_extended_PIT,
            )
        )

        # Household income
        self.households.ts.expected_income_employee.append(
            self.households.compute_employee_income(
                individual_income=self.individuals.ts.current("expected_income"),
                corr_households=self.individuals.states["Corresponding Household ID"],
                use_extended_PIT=self.use_extended_PIT,
                individual_personal_income_tax_adjustment=self.individuals.ts.current("personal_income_tax_adjustment"),
            )
        )
        self.households.ts.expected_income.append(self.households.compute_expected_income())

        # Household target consumption
        # Note: For CES substitution, we track additional taxes (like carbon tax) similar to firms
        # Currently no additional taxes are implemented, so both initial and current are zero
        # This will be updated when carbon tax or other additional taxes are added
        current_additional_taxes = np.zeros(len(self.firms.ts.current("price")))
        initial_additional_taxes = np.zeros(len(self.firms.ts.current("price")))

        if self.use_extended_consumption_tax:
            tau_vat = self.consumer_tax.get_rates()                         # Extended vector version
        else:
            tau_vat = self.central_government.states["Value-added Tax"]     # Original scalar version
        self.households.ts.target_consumption.append(
            self.households.compute_target_consumption(
                expected_inflation=self.economy.ts.current("estimated_cpi_inflation")[0],
                current_cpi=self.economy.ts.current("cpi")[0],
                initial_cpi=self.economy.ts.initial("cpi")[0],
                exogenous_total_consumption=self.exogenous.national_accounts_during[
                    "Real Household Consumption (Value)"
                ].values.flatten(),
                per_capita_unemployment_benefits=self.central_government.ts.current(
                    "unemployment_benefits_by_individual"
                )[0],
                tau_vat=tau_vat,
                use_extended_consumption_tax=self.use_extended_consumption_tax,
                assume_zero_growth=self.assume_zero_growth,
                prices=self.firms.ts.current("price"),
                initial_prices=self.firms.ts.initial("price"),
                income_tax=self.central_government.states["Income Tax"],
                employee_social_insurance_tax=self.central_government.states["Employee Social Insurance Tax"],
                taxes=current_additional_taxes,
                initial_taxes=initial_additional_taxes,
            )
        )

        # Household target investment
        self.households.ts.target_investment.append(
            self.households.compute_target_investment(
                expected_inflation=self.economy.ts.current("estimated_cpi_inflation")[0],
                current_cpi=self.economy.ts.current("cpi")[0],
                initial_cpi=self.economy.ts.initial("cpi")[0],
                exogenous_total_investment=self.exogenous.national_accounts_during[
                    "Real Household Investment (Value)"
                ].values.flatten(),
                tau_cf=self.central_government.states["Capital Formation Tax"],
                assume_zero_growth=self.assume_zero_growth,
                good_prices=self.economy.ts.current("good_prices"),
            )
        )

    def prepare_housing_market_clearing(self) -> None:
        """Prepare for housing market transactions.

        Updates property values and household housing decisions before
        market clearing.
        """
        # Update property values
        self.housing_market.update_property_value()

        # Decide on whether to remain, rent or buy
        self.households.prepare_housing_market_clearing(
            housing_data=self.housing_market.states["properties"],
            observed_fraction_value_price=self.housing_market.ts.current("observed_fraction_value_price"),
            observed_fraction_rent_value=self.housing_market.ts.current("observed_fraction_rent_value"),
            expected_hpi_growth=self.economy.ts.current("estimated_hpi_inflation")[0],
            assumed_mortgage_maturity=self.banks.parameters.mortgage_maturity,
            rental_income_taxes=self.central_government.states["Income Tax"],
        )

        # Set rent
        self.households.update_rent(
            housing_data=self.housing_market.states["properties"],
            historic_inflation=self.economy.ts.historic("cpi_inflation"),
            exogenous_inflation_before=self.exogenous.inflation_before["CPI Inflation"].values,
        )

    def clear_housing_market(self) -> None:
        """Execute housing market clearing.

        Matches buyers/renters with sellers/landlords and determines
        property transactions.
        """
        self.housing_market.clear(
            household_main_residence_tenure_status=self.households.states["Tenure Status of the Main Residence"],
            max_price_willing_to_pay=self.households.ts.current("max_price_willing_to_pay"),
            max_rent_willing_to_pay=self.households.ts.current("max_rent_willing_to_pay"),
        )

    def prepare_credit_market_clearing(self) -> None:
        """Prepare for credit market transactions.

        Updates loan demands and interest rates before market clearing.
        """
        self.firms.compute_target_credit(
            estimated_growth=self.economy.ts.current("estimated_growth")[0],
            estimated_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
        )
        self.households.compute_target_credit(
            current_sales=self.housing_market.states["current_sales"].loc[
                self.housing_market.states["current_sales"]["sales_types"] == "Rental"
            ],
        )
        self.banks.set_interest_rates(central_bank_policy_rate=self.central_bank.ts.current("policy_rate")[0])

    def clear_credit_market(self) -> None:
        """Execute credit market clearing.

        Matches borrowers with lenders and determines loan allocations
        and terms.
        """
        self.credit_market.clear(
            banks=self.banks,
            firms=self.firms,
            households=self.households,
            current_npl_firm_loans=self.economy.ts.current("npl_firm_loans")[0],
            current_npl_hh_cons_loans=self.economy.ts.current("npl_hh_cons_loans")[0],
            current_npl_mortgages=self.economy.ts.current("npl_mortgages")[0],
        )

    def process_housing_market_clearing(self) -> None:
        """Process housing market outcomes.

        Updates property ownership, rents, and related financial positions
        after market clearing.
        """
        self.housing_market.ts.observed_fraction_value_price.append(
            self.housing_market.compute_observed_fraction_value_price()
        )
        self.housing_market.ts.observed_fraction_rent_value.append(
            self.housing_market.compute_observed_fraction_rent_value()
        )
        self.housing_market.process_housing_market_clearing(
            household_states=self.households.states,
            household_received_mortgages=self.households.ts.current("received_mortgages"),
            household_financial_wealth=self.households.ts.current("wealth_financial_assets"),
        )
        self.households.process_housing_market_clearing(
            housing_data=self.housing_market.states["properties"],
            social_housing_function=self.central_government.functions["social_housing"],
            current_sales=self.housing_market.states["current_sales"].loc[
                self.housing_market.states["current_sales"]["sales_types"] == "Sell"
            ],
            current_unemployment_benefits_by_individual=self.central_government.ts.current(
                "unemployment_benefits_by_individual"
            )[0],
        )

    def process_credit_market_clearing(self) -> None:
        """Process credit market outcomes.

        Updates loan positions, interest payments, and related financial
        positions after market clearing.
        """
        # Handle debt installments
        self.firms.ts.debt_installments.append(self.credit_market.pay_firm_installments())
        self.firms.ts.total_debt_installments.append([self.firms.ts.current("debt_installments").sum()])
        self.households.ts.debt_installments.append(self.credit_market.pay_household_installments())
        self.households.ts.total_debt_installments.append([self.households.ts.current("debt_installments").sum()])
        self.credit_market.remove_repaid_loans()

        # Compute aggregates
        self.credit_market.compute_aggregates()

        # Calculate firm debt
        self.firms.ts.short_term_loan_debt.append(self.credit_market.compute_outstanding_short_term_loans_by_firm())
        self.firms.ts.long_term_loan_debt.append(self.credit_market.compute_outstanding_long_term_loans_by_firm())
        self.firms.ts.debt.append(self.firms.compute_debt())

        # Calculate the interest on loans paid by firms
        self.firms.ts.interest_paid_on_loans.append(self.credit_market.compute_interest_paid_by_firm())

        # Calculate the interest on deposits received/paid by firms
        self.firms.ts.interest_paid_on_deposits.append(
            self.firms.compute_interest_paid_on_deposits(
                bank_interest_rate_on_firm_deposits=self.banks.ts.current("interest_rate_on_firm_deposits"),
                bank_overdraft_rate_on_firm_deposits=self.banks.ts.current("overdraft_rate_on_firm_deposits"),
            )
        )

        # Calculate paid interest of firms
        self.firms.ts.interest_paid.append(self.firms.compute_interest_paid())

        # Calculate household debt
        self.households.ts.consumption_loan_debt.append(
            self.credit_market.compute_outstanding_consumption_loans_by_household()
        )
        self.households.ts.mortgage_debt.append(self.credit_market.compute_outstanding_mortgages_by_household())
        self.households.ts.debt.append(self.households.compute_debt())
        self.households.ts.debt_histogram.append(get_histogram(self.households.ts.current("debt"), self.scale))

        # Calculate the interest on loans paid by households
        self.households.ts.interest_paid_on_loans.append(self.credit_market.compute_interest_paid_by_household())

        # Calculate the interest on deposits received/paid by households
        self.households.ts.interest_paid_on_deposits.append(
            self.households.compute_interest_paid_on_deposits(
                bank_interest_rate_on_household_deposits=self.banks.ts.current("interest_rate_on_household_deposits"),
                bank_overdraft_rate_on_household_deposits=self.banks.ts.current("overdraft_rate_on_household_deposits"),
            )
        )

        # Calculate paid interest of households
        self.households.ts.interest_paid.append(self.households.compute_interest_paid())

        # Calculate the interest on loans received by banks
        self.banks.ts.interest_received_on_loans.append(self.credit_market.compute_interest_received_by_bank())

    def prepare_goods_market_clearing(self) -> None:
        """Prepare for goods market transactions.

        Updates production plans, consumption demands, and prices before
        market clearing.
        """
        self.firms.prepare_goods_market_clearing(
            exchange_rate_usd_to_lcu=self.exchange_rate_usd_to_lcu,
            previous_good_prices=self.economy.ts.current("good_prices"),
            expected_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            extra_marginal_taxes=self.extra_marginal_taxes_firm,
        )
        self.households.prepare_goods_market_clearing(
            exchange_rate_usd_to_lcu=self.exchange_rate_usd_to_lcu,
        )
        self.government_entities.prepare_goods_market_clearing(
            n_industries=self.economy.n_industries,
            exchange_rate_usd_to_lcu=self.exchange_rate_usd_to_lcu,
            exogenous_gov_consumption_before=(
                None
                if "Real Government Consumption (Value)" not in self.exogenous.national_accounts_before.columns
                else self.exogenous.national_accounts_before["Real Government Consumption (Value)"].values.flatten()
            ),
            exogenous_gov_consumption_during=(
                None
                if "Real Government Consumption (Value)" not in self.exogenous.national_accounts_during.columns
                else self.exogenous.national_accounts_during["Real Government Consumption (Value)"].values.flatten()
            ),
            initial_good_prices=self.economy.ts.initial("good_prices"),
            current_good_prices=self.economy.ts.current("good_prices"),
            historic_ppi=np.array(self.economy.ts.historic("ppi")).flatten(),
            expected_inflation=self.economy.ts.current("estimated_ppi_inflation")[0],
            expected_growth=self.economy.ts.current("estimated_growth")[0],
            forecasting_window=self.forecasting_window,
            assume_zero_growth=self.assume_zero_growth,
            assume_zero_noise=self.assume_zero_noise,
        )

    def update_realised_metrics(self, timestep: Timestep) -> None:
        """Update realized economic outcomes after market clearing.

        This method coordinates the comprehensive updating of all economic metrics after markets
        have cleared. It processes the results of market interactions and computes derived
        economic indicators across eight major categories:

        1. Economic Indicators:
           - Price indices (PPI, CPI)
           - Economic growth rates
           - House price indices
           - Labor market metrics (employment, unemployment)
           - Rental market aggregates

        2. Global Trade and Capital Formation:
           - International trade flows
           - Import/export tracking
           - Gross fixed capital formation
           - Input costs (intermediate and capital)

        3. Firm Production and Costs:
           - Production volumes and nominal values
           - Wages and labor costs
           - Inventory management
           - Input utilization
           - Emissions (if enabled)

        4. Firm Financial Metrics:
           - Sales and revenue
           - Profits and taxes
           - Corporate financial positions
           - Insolvency metrics
           - Debt aggregates

        5. Individual and Household Income:
           - Employment income
           - Social transfers
           - Financial asset income
           - Rental income
           - Total household income

        6. Household Wealth and Consumption:
           - Consumption patterns
           - Investment decisions
           - Wealth positions
           - Debt management
           - Insolvency handling

        7. Government and Banking:
           - Tax collection
           - Government revenue and deficit
           - Bank profits and equity
           - Interest payments
           - Market share metrics

        8. GDP and National Accounts:
           - GDP components
           - Value added
           - National income
           - Sectoral balances

        The method ensures consistency between micro-level agent behaviors and macro-level
        economic outcomes, maintaining stock-flow consistency throughout the economy.

        Note:
            This method should be called after all markets (goods, labor, credit, housing)
            have cleared and agents have executed their planned transactions.

        Side Effects:
            Updates numerous time series variables across all economic agents and markets,
            reflecting the realized outcomes of the current period's economic activity.
        """
        # Firms distribute bought goods
        self.firms.distribute_bought_goods()

        # A1. ECONOMIC INDICATORS
        # Update core economic indicators and market metrics
        self.economy.compute_price_indicators(
            firm_real_amount_bought=self.firms.ts.current("real_amount_bought"),
            firm_nominal_amount_spent=self.firms.ts.current("nominal_amount_spent_in_lcu"),
            household_real_amount_bought=self.households.ts.current("real_amount_bought"),
            household_nominal_amount_spent=self.households.ts.current("nominal_amount_spent_in_lcu"),
            government_real_amount_bought=self.government_entities.ts.current("real_amount_bought"),
            government_nominal_amount_spent=self.government_entities.ts.current("nominal_amount_spent_in_lcu"),
            firms_real_amount_bought_as_capital_goods=self.firms.ts.current("real_amount_bought_as_capital_goods"),
        )
        self.economy.compute_inflation()
        self.economy.compute_growth(
            current_production=self.firms.ts.current("production"),
            prev_production=self.firms.ts.prev("production"),
            industries=self.firms.states["Industry"],
        )
        self.economy.compute_house_price_index(
            current_property_values=self.housing_market.ts.current("property_values"),
            previous_property_values=self.housing_market.ts.prev("property_values"),
        )
        self.economy.compute_labour_market_aggregates(
            current_individual_activity_status=self.individuals.states["Activity Status"],
            current_firm_labour_inputs=self.firms.ts.current("labour_inputs"),
            current_desired_firm_labour_inputs=self.firms.ts.current("desired_labour_inputs"),
            num_ind_employed_before_cleaning=self.labour_market.ts.current("num_employed_individuals_before_clearing")[
                0
            ],
            num_ind_newly_joining=self.labour_market.ts.current("num_individuals_newly_joining")[0],
            num_ind_newly_leaving=self.labour_market.ts.current("num_individuals_newly_leaving")[0],
        )
        self.economy.compute_rental_market_aggregates(
            real_rent_paid=self.households.ts.current("rent"),
            imp_rent_paid=self.households.ts.current("rent_imputed"),
            rental_income=self.households.ts.current("income_rental"),
        )

        # B1. GLOBAL TRADE AND CAPITAL FORMATION
        # Record international trade flows and capital formation
        self.economy.record_global_trade(
            firms=self.firms,
            households=self.households,
            government_entities=self.government_entities,
            tau_export=self.central_government.states["Export Tax"],
        )

        # Update gross fixed capital formation
        self.firms.ts.gross_fixed_capital_formation.append(
            self.firms.compute_gross_fixed_capital_formation(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )

        # C1. FIRM PRODUCTION AND COSTS
        # Update input costs and production metrics
        self.firms.update_total_newly_bought_costs(
            current_good_prices=self.economy.ts.current("good_prices"),
            extra_marginal_taxes=self.extra_marginal_taxes_firm,
        )

        # Execute and record productivity investment after capital purchases are known
        self.firms.execute_productivity_investment()

        self.firms.ts.demand.append(self.firms.compute_demand())

        self.firms.ts.production_nominal.append(
            self.firms.compute_nominal_production(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )

        # C2. WAGES AND LABOR
        self.firms.update_total_wages_paid(
            corresponding_firm=self.individuals.states["Corresponding Firm ID"],
            individual_wages=self.individuals.ts.current("employee_income"),
            income_taxes=self.central_government.states["Income Tax"],
            employee_social_insurance_tax=self.central_government.states["Employee Social Insurance Tax"],
            employer_social_insurance_tax=self.central_government.states["Employer Social Insurance Tax"],
            cpi=self.wage_price_index(),
            use_extended_PIT=self.use_extended_PIT,
            individuals_personal_income_tax_paid=self.individuals.ts.current("personal_income_tax_paid"),
            individuals_personal_income_tax_adjustment=self.individuals.ts.current("personal_income_tax_adjustment"),
        )

        # C3. EMISSIONS AND INVENTORY
        if self.add_emissions:
            readjusted_factors = (
                self.emission_factors_lcu / self.economy.ts.current("good_prices")[self.emitting_indices]
            )
            # CH4 is producer-based (tCO2e per base-year LCU of the emitting sector's
            # own production, applied to its real output in Firms.update_emissions), so
            # the factors are passed unadjusted -- no division by the good's price.
            readjusted_factors_ch4 = (
                np.asarray(self.emission_factors_lcu_ch4, dtype=float)
                if self.emission_factors_lcu_ch4 is not None
                else None
            )
            self.firms.update_emissions(
                readjusted_factors=readjusted_factors,
                emitting_indices=self.emitting_indices,
                use_emission_multiplier=self.use_emission_multiplier,
                readjusted_factors_ch4=readjusted_factors_ch4,
                emitting_indices_ch4=self.emitting_indices_ch4,
                b06_oil_emission_share=self.b06_oil_emission_share,
            )

        self.firms.ts.used_intermediate_inputs.append(self.firms.compute_used_intermediate_inputs())
        self.firms.ts.used_intermediate_inputs_costs.append(
            self.firms.compute_used_intermediate_inputs_costs(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.used_capital_inputs.append(self.firms.compute_used_capital_inputs())
        self.firms.ts.used_capital_inputs_costs.append(
            self.firms.compute_used_capital_inputs_costs(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.inventory.append(self.firms.compute_inventory())
        self.firms.ts.inventory_nominal.append(
            self.firms.compute_nominal_inventory(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.intermediate_inputs_stock.append(self.firms.compute_intermediate_inputs_stock())
        self.firms.ts.intermediate_inputs_stock_value.append(
            self.firms.compute_intermediate_inputs_stock_value(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.intermediate_inputs_stock_industry.append(
            self.firms.ts.current("intermediate_inputs_stock").sum(axis=0)
        )
        self.firms.ts.capital_inputs_stock.append(self.firms.compute_capital_inputs_stock())
        self.firms.ts.capital_inputs_stock_value.append(
            self.firms.compute_capital_inputs_stock_value(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )
        self.firms.ts.capital_inputs_stock_industry.append(self.firms.ts.current("capital_inputs_stock").sum(axis=0))

        # D1. FIRM FINANCIAL METRICS
        # Update firm financial positions
        self.firms.ts.total_inventory_change.append(self.firms.compute_total_inventory_change())
        self.firms.ts.total_sales.append(self.firms.compute_total_sales())
        self.firms.ts.taxes_paid_on_production.append(
            self.firms.compute_taxes_paid_on_production(
                taxes_less_subsidies_rates=self.central_government.states["Taxes Less Subsidies Rates"],
            )
            # OBPS in "cash" mode: the emitting firms pay the period's charge (or
            # receive the rebate) as a production tax, so it reaches profits, unit
            # costs, deposits and -- through taxes_production -- government revenue.
            + self.obps_cash_charge_by_firm()
        )
        if self.use_extended_consumption_tax:               # Apply consumption tax to firm intermediate input consumption
            self.firms.ts.consumer_tax_paid.append(
                self.firms.compute_consumer_taxes_paid(
                    use_PST=self.consumer_tax.use_PST,
                    tau_vat_firm=self.consumer_tax.get_rates(),
                )
            )
        else:
            self.firms.ts.consumer_tax_paid.append(0)       # NOTE: original implementation did not apply to firms

        self.firms.ts.profits.append(self.firms.compute_profits())
        self.firms.ts.unit_costs.append(self.firms.compute_unit_costs())
        # opt-in Productivity Mega Deduction tax base (None -> base = profits).
        self._pmd_tax_base = self._pmd_taxable_profits()
        if self._pmd_tax_base is None:
            self.firms.ts.corporate_taxes_paid.append(
                self.firms.compute_corporate_taxes_paid(
                    tau_firm=self.central_government.states["Profit Tax"],
                )
            )
        else:
            self.firms.ts.corporate_taxes_paid.append(
                self.central_government.states["Profit Tax"] * np.maximum(0.0, self._pmd_tax_base)
            )

        # D2. FIRM BALANCE SHEETS
        self.firms.ts.gross_operating_surplus_mixed_income.append(
            self.firms.compute_gross_operating_surplus_mixed_income()
        )
        self.firms.ts.deposits.append(self.firms.compute_deposits())
        self.firms.ts.equity.append(
            self.firms.compute_equity(
                current_good_prices=self.economy.ts.current("good_prices"),
                extra_marginal_taxes=self.extra_marginal_taxes_firm,
            )
        )

        # D3. FIRM INSOLVENCY
        npl_firm_loans = self.firms.handle_insolvency(credit_market=self.credit_market)
        self.economy.ts.npl_firm_loans.append([npl_firm_loans])

        firm_insolvency_rate, num_insolvent_firms_by_sector = self.firms.compute_insolvency_rate()
        self.economy.ts.firm_insolvency_rate.append([firm_insolvency_rate])
        self.economy.ts.num_insolvent_firms_by_sector.append(num_insolvent_firms_by_sector)

        self.firms.ts.total_debt.append([self.firms.compute_total_debt()])
        self.firms.ts.total_deposits.append([self.firms.compute_total_deposits()])

        # E1. INDIVIDUAL AND HOUSEHOLD INCOME
        # Update individual income components
        self.individuals.ts.income.append(
            self.individuals.compute_income(
                firm_profits=self.firms.ts.current("profits"),
                bank_profits=self.banks.ts.current("profits"),
                cpi=self.economy.ts.current("cpi")[0],
                wage_cpi=self.wage_price_index(),
                income_taxes=self.central_government.states["Income Tax"],
                tau_firm=self.central_government.states["Profit Tax"],
                use_extended_PIT=self.use_extended_PIT,
            )
        )
        self.individuals.ts.income_histogram.append(get_histogram(self.individuals.ts.current("income"), self.scale))

        # E2. HOUSEHOLD INCOME COMPONENTS
        # Recalculate rental income with final housing market data and overwrite the planned value
        final_income_rental = self.households.compute_rental_income(
            housing_data=self.housing_market.states["properties"],
            income_taxes=self.central_government.states["Income Tax"],
        )
        self.households.ts.dicts["income_rental"][-1] = final_income_rental
        self.households.ts.dicts["total_income_rental"][-1] = [final_income_rental.sum()]

        self.households.ts.income_employee.append(
            self.households.compute_employee_income(
                individual_income=self.individuals.ts.current("employee_income"),
                corr_households=self.individuals.states["Corresponding Household ID"],
                use_extended_PIT=self.use_extended_PIT,
                individual_personal_income_tax_adjustment=self.individuals.ts.current("personal_income_tax_adjustment"),
            )
        )
        self.households.ts.total_income_employee.append([self.households.ts.current("income_employee").sum()])
        self.households.ts.income_social_transfers.append(
            self.households.compute_social_transfer_income(
                total_other_social_transfers=self.central_government.ts.current("total_other_benefits")[0],
                cpi=self.economy.ts.current("cpi")[0],
            )
        )
        self.households.ts.total_income_social_transfers.append(
            [self.households.ts.current("income_social_transfers").sum()]
        )
        self.households.ts.income_financial_assets.append(self.households.compute_income_from_financial_assets())
        self.households.ts.total_income_financial_assets.append(
            [self.households.ts.current("income_financial_assets").sum()]
        )
        self.households.ts.income.append(self.households.compute_income())
        self.households.ts.income_histogram.append(get_histogram(self.households.ts.current("income"), self.scale))

        # E3. HOUSEHOLD METRICS
        rent_div_income = np.divide(
            self.households.ts.current("rent"),
            self.households.ts.current("income"),
            out=np.zeros(self.households.ts.current("rent").shape),
            where=self.households.ts.current("income") != 0.0,
        )
        self.households.ts.rent_div_income_histogram.append(get_histogram(rent_div_income, None))

        # F1. HOUSEHOLD WEALTH AND CONSUMPTION
        # Update household financial positions
        if self.add_emissions:
            readjusted_factors = (
                self.emission_factors_lcu / self.economy.ts.current("good_prices")[self.emitting_indices]
            )
            readjusted_factors_ch4 = (
                self.emission_factors_lcu_ch4 / self.economy.ts.current("good_prices")[self.emitting_indices_ch4]
                if self.emission_factors_lcu_ch4 is not None
                else None
            )
        else:
            readjusted_factors = None
            readjusted_factors_ch4 = None

        if self.use_extended_consumption_tax:
            tau_vat = self.consumer_tax.get_rates()                         # Extended vector version
        else:
            tau_vat = self.central_government.states["Value-added Tax"]     # Original scalar version
        self.households.update_consumption_and_investment(
            tau_vat=tau_vat,
            tau_cf=self.central_government.states["Capital Formation Tax"],
            add_emissions=self.add_emissions,
            use_emission_multiplier=self.use_emission_multiplier,
            use_extended_consumption_tax=self.use_extended_consumption_tax,
            readjusted_factors=readjusted_factors,
            emitting_indices=self.emitting_indices,
            readjusted_factors_ch4=readjusted_factors_ch4,
            emitting_indices_ch4=self.emitting_indices_ch4,
            b06_oil_emission_share=self.b06_oil_emission_share,
        )
        self.households.update_wealth(
            housing_data=self.housing_market.states["properties"],
            tau_cf=self.central_government.states["Capital Formation Tax"],
            use_extended_consumption_tax=self.use_extended_consumption_tax,
            tau_vat=tau_vat,
        )
        self.households.ts.wealth_histogram.append(get_histogram(self.households.ts.current("wealth"), self.scale))
        self.households.ts.net_wealth.append(self.households.compute_net_wealth())

        # F2. HOUSEHOLD INSOLVENCY
        household_insolvency_rate, npl_hh_cons_loans, npl_mortgages = self.households.handle_insolvency(
            banks=self.banks,
            credit_market=self.credit_market,
        )
        self.economy.ts.household_insolvency_rate.append([household_insolvency_rate])
        self.economy.ts.npl_hh_cons_loans.append([npl_hh_cons_loans])
        self.economy.ts.npl_mortgages.append([npl_mortgages])

        # F3. INDIVIDUAL AND HOUSEHOLD STATES TIMESERIES
        self.individuals.ts.education.append(self.convert_enum_to_numpy(self.individuals.states["Education"]))
        self.individuals.ts.activity_status.append(self.convert_enum_to_numpy(self.individuals.states["Activity Status"]))
        self.individuals.ts.employment_industry.append(np.nan_to_num(self.individuals.states["Employment Industry"], nan=-1))
        self.individuals.ts.corr_hh.append(self.individuals.states["Corresponding Household ID"])

        self.households.ts.n_adults.append(self.households.states["Number of Adults"])
        self.households.ts.hh_type.append(self.convert_enum_to_numpy(self.households.states["Type"]))
        self.households.ts.corr_property_owner.append(self.households.states["Corresponding Property Owner"])

        # G1. GOVERNMENT AND BANKING
        # Update government consumption
        self.government_entities.record_consumption(
            add_emissions=self.add_emissions,
            readjusted_factors=readjusted_factors,
            emitting_indices=self.emitting_indices,
        )

        # G2. BANKING METRICS
        self.banks.ts.interest_received_on_deposits.append(
            self.banks.compute_interest_received_on_deposits(
                central_bank_policy_rate=self.central_bank.ts.current("policy_rate"),
            )
        )
        self.banks.ts.profits.append(self.banks.compute_profits())
        self.banks.ts.profits_histogram.append(get_histogram(self.banks.ts.current("profits"), self.scale))

        # G3. BANK BALANCE SHEETS
        self.banks.update_deposits(
            current_firm_deposits=self.firms.ts.current("deposits"),
            current_household_deposits=self.households.ts.current("wealth_deposits"),
            firm_corresponding_bank=self.firms.states["Corresponding Bank ID"],
            households_corresponding_bank=self.households.states["Corresponding Bank ID"],
        )
        self.banks.update_loans(credit_market=self.credit_market)

        self.banks.ts.market_share.append(self.banks.compute_market_share())
        self.banks.ts.market_share_histogram.append(get_histogram(self.banks.ts.current("market_share"), None))

        self.banks.ts.equity.append(
            self.banks.compute_equity(
                profit_taxes=self.central_government.states["Profit Tax"],
            )
        )
        self.banks.ts.equity_histogram.append(get_histogram(self.banks.ts.current("equity"), self.scale))

        self.banks.ts.liability.append(self.banks.compute_liability())
        self.banks.ts.liability_histogram.append(get_histogram(self.banks.ts.current("liability"), self.scale))

        self.banks.ts.deposits.append(self.banks.compute_deposits())
        self.banks.ts.deposits_histogram.append(get_histogram(self.banks.ts.current("deposits"), self.scale))

        # G4. BANK INSOLVENCY
        self.central_government.ts.bank_equity_injection.append(
            [self.banks.handle_insolvency(credit_market=self.credit_market)]
        )
        self.economy.ts.bank_insolvency_rate.append([self.banks.compute_insolvency_rate()])

        # G5. GOVERNMENT REVENUE
        # General government fields
        self.central_government.compute_taxes(
            current_ind_employee_income=self.individuals.ts.current("employee_income"),
            current_total_rent_paid=self.households.ts.current("rent")[
                self.households.states["Tenure Status of the Main Residence"] == 3
            ].sum(),
            current_income_financial_assets=self.households.ts.current("income_financial_assets"),
            current_ind_activity=self.individuals.states["Activity Status"],
            current_ind_realised_cons=self.households.ts.current("consumption"),
            current_ind_consumption_by_good=self.households.ts.current("consumption_by_good"),
            current_bank_profits=self.banks.ts.current("profits"),
            current_firm_production=self.firms.ts.current("production"),
            current_firm_price=self.firms.ts.current("price"),
            # PMD: government taxes the same base the firms paid on.
            current_firm_profits=(self.firms.ts.current("profits")
                                  if getattr(self, "_pmd_tax_base", None) is None
                                  else self._pmd_tax_base),
            current_firm_industries=self.firms.states["Industry"],
            taxes_less_subsidies_rates=self.central_government.states["Taxes Less Subsidies Rates"],
            current_household_new_real_wealth=self.households.ts.current("investment"),
            current_total_exports=self.economy.ts.current("exports_before_taxes").sum(),
            use_extended_PIT=self.use_extended_PIT,
            use_extended_consumption_tax=self.use_extended_consumption_tax,
            individuals_personal_income_tax_paid=self.individuals.ts.current("personal_income_tax_paid"),
            individuals_personal_income_tax_adjustment = self.individuals.ts.current("personal_income_tax_adjustment"),
            firm_consumer_tax_paid=self.firms.ts.current("consumer_tax_paid"),
            tau_vat=tau_vat,
            extra_production_taxes=float(np.sum(getattr(self, "obps_cash_by_industry", 0.0))),
        )

        # General government fields
        self.central_government.ts.taxes_on_products.append([self.central_government.compute_taxes_on_products()])
        self.central_government.ts.revenue.append(
            [
                self.central_government.compute_revenue(
                    household_rent_paid_to_government=self.households.states["Rent paid to Government"]
                )
            ]
        )
        self.central_government.ts.deficit.append(
            self.central_government.compute_deficit(
                current_ind_activity=self.individuals.states["Activity Status"],
                current_household_social_transfers=self.households.ts.current("income_social_transfers"),
                current_government_nominal_amount_spent=self.government_entities.ts.current(
                    "nominal_amount_spent_in_lcu"
                ),
                government_interest_rates=self.central_bank.ts.current("policy_rate")[0],
            )
        )
        self.central_government.ts.debt.append(self.central_government.compute_debt())

        # Compute GDP
        self.economy.compute_gdp(
            total_output=(self.firms.ts.current("price") * self.firms.ts.current("production")).sum(),
            sectoral_sales=np.bincount(
                self.firms.states["Industry"],
                weights=self.firms.ts.current("total_sales"),
                minlength=self.economy.n_industries,
            ),
            sectoral_intermediate_consumption=np.bincount(
                self.firms.states["Industry"],
                weights=self.firms.ts.current("used_intermediate_inputs_costs"),
                minlength=self.economy.n_industries,
            ),
            taxes_on_products=self.central_government.ts.current("taxes_on_products")[0],
            taxes_on_production=self.central_government.ts.current("taxes_production")[0],
            rent_paid=0.0 if self.housing_services_in_household_io else self.economy.ts.current("total_real_rent_paid")[0],
            rent_imputed=(
                0.0 if self.housing_services_in_household_io else self.economy.ts.current("total_imp_rent_paid")[0]
            ),
            hh_consumption=self.households.ts.current("total_consumption")[0],
            gov_consumption=self.government_entities.ts.current("total_consumption")[0],
            change_in_inventories=self.firms.ts.current("total_inventory_change").sum()
            + self.firms.ts.current("total_intermediate_inputs_bought_costs").sum()
            - self.firms.ts.current("used_intermediate_inputs_costs").sum(),
            gross_fixed_capital_formation=self.firms.ts.current("total_capital_inputs_bought_costs").sum()
            + (1 + self.central_government.states["Capital Formation Tax"])
            * self.households.ts.current("investment").sum(),
            exports=self.economy.ts.current("exports").sum(),
            imports=self.economy.ts.current("imports").sum(),
            operating_surplus=self.firms.ts.current("gross_operating_surplus_mixed_income").sum(),
            wages=self.firms.ts.current("total_wage").sum(),
            rent_received=0.0
            if self.housing_services_in_household_io
            else self.economy.ts.current("total_real_rent_rec")[0]
            + self.central_government.ts.current("taxes_rental_income")[0],
            central_government_rent_received=(
                0.0 if self.housing_services_in_household_io else self.central_government.ts.current("total_rent_received")[0]
            ),
            running_multiple_countries=self.running_multiple_countries,
        )
    
    def update_population_structure(self) -> None:
        """Update demographic composition.

        Applies demographic changes (aging, retirement, etc.) to the
        population of individual agents.
        """
        self.individuals.update_demography()

    def get_goods_market_participants(self) -> list[Agent | RestOfTheWorld]:
        """Get all participants in the goods market.

        Returns:
            list[Agent | RestOfTheWorld]: List of agents participating in
                goods market transactions
        """
        return [self.firms, self.households, self.government_entities]

    def iterate_policies(self, year:int) -> None:
        """Iterate policies for a certain year.
            
        Args:
            year (int): Year
        """
        if self.use_extended_PIT:
            self.personal_income_tax.iterate_policies(year)
        if self.use_extended_consumption_tax:
            self.consumer_tax.iterate_policies(year)
    
    def update_states_from_data(self, year:int) -> None:
        """Update individual states that rely on FIN data to the current timestep (even though the data is yearly)
            
        Args:
            year (int): Year
        """

        if self.use_extended_PIT and self.donation_augmentation is not None:
            self.individuals.states["Total Eligible Donations"] = self.donation_augmentation.update_states_from_data(
                age=self.individuals.states["Age"],
                income_unscaled=(
                    self.individuals.ts.current("taxable_income") 
                    / self.scale * self.personal_income_tax.increments_per_year
                ),
                scale=self.scale,
                increments_per_year=self.personal_income_tax.increments_per_year,
            )

    def convert_enum_to_numpy(self, temp_enum: list[Enum])-> np.ndarray:
        """Convert Enum class values to int

        Args:
            temp_enum (list[Enum]): Emum list

        Returns:
            temp_np: numpy array of Enum values
        """
        
        temp_np = np.empty(len(temp_enum), np.int8)
        for i in range(len(temp_enum)):
            temp_np[i] = int(temp_enum[i].value)

        return temp_np
    
    def save_to_h5(self, h5_file: h5py.File) -> None:
        """Save complete country state to HDF5.

        Saves the full state of all agents, markets, and economic variables
        to an HDF5 file for later analysis or continuation.

        Args:
            h5_file (h5py.File): Open HDF5 file to save to
        """
        group = h5_file.create_group(self.country_name)
        self.firms.save_to_h5(group)
        # self.firms.save_industry_firms_df(group)

        self.individuals.save_to_h5(group)
        self.households.save_to_h5(group)
        self.households.save_consumption_weights(group)
        self.government_entities.save_to_h5(group)
        self.central_government.save_to_h5(group)
        self.banks.save_to_h5(group)
        self.central_bank.save_to_h5(group)
        self.economy.save_to_h5(group)

        self.labour_market.save_to_h5(group)
        self.credit_market.save_to_h5(group)
        self.housing_market.save_to_h5(group)

        self.exogenous.save_to_h5(group)

    def save_to_h5_selective(self, agents, h5_file: h5py.File) -> None:
        """Save country state for selected agents to HDF5.

        Saves the full state of selected agents, markets, and economic variables
        to an HDF5 file for later analysis or continuation.

        Args:
            agents (list[str]): List of agents to save
            h5_file (h5py.File): Open HDF5 file to save to
        """
        print(agents)
        group = h5_file.create_group(self.country_name)
        if agents is not None:
            if 'firms' in agents:
                # print("saving firms")
                self.firms.save_to_h5(group)
                # self.firms.save_industry_firms_df(group)
            if 'individuals' in agents:
                # print("saving individuals")
                self.individuals.save_to_h5(group)
            if 'households' in agents:
                # print("saving households")
                self.households.save_to_h5(group)
                self.households.save_consumption_weights(group)
            if 'government_entities' in agents:
                # print("saving government_entities")
                self.government_entities.save_to_h5(group)
            if 'central_government' in agents:
                # print("saving central_government")
                self.central_government.save_to_h5(group)
            if 'banks' in agents:
                # print("saving banks")
                self.banks.save_to_h5(group)
            if 'central_bank' in agents:
                # print("saving central_bank")
                self.central_bank.save_to_h5(group)
            if 'economy' in agents:
                # print("saving economy")
                self.economy.save_to_h5(group)
            if 'markets' in agents:
                # print("saving markets")
                self.labour_market.save_to_h5(group)
                self.credit_market.save_to_h5(group)
                self.housing_market.save_to_h5(group)
            if 'exogenous' in agents:
                # print("saving exogenous")
                self.exogenous.save_to_h5(group)
        else:
            self.firms.save_to_h5(group)
            # self.firms.save_industry_firms_df(group)
            self.individuals.save_to_h5(group)
            self.households.save_to_h5(group)
            self.households.save_consumption_weights(group)
            self.government_entities.save_to_h5(group)
            self.central_government.save_to_h5(group)
            self.banks.save_to_h5(group)
            self.central_bank.save_to_h5(group)
            self.economy.save_to_h5(group)
            self.labour_market.save_to_h5(group)
            self.credit_market.save_to_h5(group)
            self.housing_market.save_to_h5(group)
            self.exogenous.save_to_h5(group)

    def save_to_h5_selective_timeseries(self, countries, agents, variables, h5_file: h5py.File) -> None:
        """Save selected timeseries for a country state to HDF5.

        Saves the selected state of selected agents, markets, and economic variables
        to an HDF5 file for later analysis or continuation.

        Args:
            countries (list[str]): List of countries to save
            agents (list[str]): List of agents to save
            variables (list[str]): List of variables to save
            h5_file (h5py.File): Open HDF5 file to save to
        """
        debug = False

        if debug: print(f"{self.country_name}.save_to_h5_selective_timeseries()")

        agent_country_subset = []
        variables_country_sunset = []
        for i in range(len(variables)):                         # identify pertinent variables
            if self.country_name == countries[i]:
                agent_country_subset.append(agents[i])
                variables_country_sunset.append(variables[i])

        group = h5_file.create_group(self.country_name)
        if agent_country_subset is not None:

            if 'policies' in agent_country_subset and self.use_extended_PIT:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'policies' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.ts.write_selective_nonhomogeneous_timeseries_to_h5("policies", group, variables_agent_subset)
            
            if 'firms' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'firms' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.firms.ts.write_selective_timeseries_to_h5("firms", group, variables_agent_subset)

            if 'individuals' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'individuals' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.individuals.ts.write_selective_timeseries_to_h5("individuals", group, variables_agent_subset)

            if 'households' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'households' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.households.ts.write_selective_timeseries_to_h5("households", group, variables_agent_subset)
                self.households.save_consumption_weights(group)

            if 'government_entities' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'government_entities' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.government_entities.ts.write_selective_timeseries_to_h5("government_entities", group, variables_agent_subset)

            if 'central_government' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'central_government' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.central_government.ts.write_selective_timeseries_to_h5("central_government", group, variables_agent_subset)

            if 'banks' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'banks' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.banks.ts.write_selective_timeseries_to_h5("banks", group, variables_agent_subset)

            if 'central_bank' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'central_bank' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.central_bank.ts.write_selective_timeseries_to_h5("central_bank", group, variables_agent_subset)

            if 'economy' in agent_country_subset:
                agent_agent_subset = []
                variables_agent_subset = []
                for j in range(len(variables_country_sunset)):  # identify pertinent variables
                    if 'economy' == agent_country_subset[j]:
                        agent_agent_subset.append(agent_country_subset[j])
                        variables_agent_subset.append(variables_country_sunset[j])
                if debug: print(f"saving {agent_agent_subset} {variables_agent_subset}")

                self.economy.ts.write_selective_timeseries_to_h5("economy", group, variables_agent_subset)

            if 'markets' in agent_country_subset:
                self.labour_market.save_to_h5(group)
                self.credit_market.save_to_h5(group)
                self.housing_market.save_to_h5(group)

            if 'exogenous' in agent_country_subset:
                self.exogenous.save_to_h5(group)
        else:
            self.firms.save_to_h5(group)
            # self.firms.save_industry_firms_df(group)
            self.individuals.save_to_h5(group)
            self.households.save_to_h5(group)
            self.households.save_consumption_weights(group)
            self.government_entities.save_to_h5(group)
            self.central_government.save_to_h5(group)
            self.banks.save_to_h5(group)
            self.central_bank.save_to_h5(group)
            self.economy.save_to_h5(group)
            self.labour_market.save_to_h5(group)
            self.credit_market.save_to_h5(group)
            self.housing_market.save_to_h5(group)
            self.exogenous.save_to_h5(group)

    def write_selective_timeseries_to_h5(self, agent_name: str, country_group: h5py.Group, variables: list[str]) -> None:
        """Write selected time series data to an HDF5 file.

        Args:
            agent_name (str): Name of the agent (used as group name in HDF5)
            country_group (h5py.Group): HDF5 group to write to
            variables (list[str]): List of variables to save

        Note:
            Handles errors for inhomogeneous shapes by logging the problematic fields
        """
        agent_group = country_group.create_group(agent_name)
        for field in self.get_keys():
            if field in variables:
                try:
                    ts_data = np.array(self.historic(field))
                    self.write_field_to_h5(ts_data, field, agent_group)
                except ValueError:
                    logging.error("inhomogeneous shape", agent_name, field)
                    for i in range(len(self.historic(field))):
                        logging.error(self.historic(field)[i].shape)
    
    def _pmd_taxable_profits(self):
        """PMD tax base for this step, or None when the experiment is off.

        Also advances the PMD step counter and switches on the desired-capital hook, so
        it runs whenever PMD_EPS > 0 even with PMD_TAX off (the base then equals profits).
        """
        from macromodel.policy import pmd

        cfg = pmd.config()
        if cfg is None:
            return None
        state = getattr(self, "_pmd_state", None)
        if state is None:
            state = self._pmd_state = pmd.PMDCountryState(
                cfg, self.firms._industry_names, self.country_name)
        base = state.taxable_profits(
            self.firms,
            good_prices=np.asarray(self.economy.ts.current("good_prices"), dtype=float),
            profits=self.firms.ts.current("profits"),
            tau=float(self.central_government.states["Profit Tax"]),
        )
        return base if cfg.tax else None

    def apply_investment_tax_credit(self, credits_by_industry: dict[int, float],
                                    steps_per_year: int) -> None:
        """Refund investment tax credits to firms, via the production-tax channel.

        A refundable ITC is cash back to the investing firm. The model has no direct
        firm-transfer instrument, but ``Taxes Less Subsidies Rates`` is a per-industry rate
        on production value where a NEGATIVE value is a subsidy -- and it flows through
        taxes paid, into profits, into deposits, which is the cash-flow effect an ITC has.

        APPROXIMATION, stated plainly: the credit is a capital subsidy and this delivers it
        as a production subsidy of equal value. The dollar amount transferred is right; its
        incidence is not. A firm receives it in proportion to output rather than to what it
        built, so within sector D the split across firms differs from reality. Sector-level
        cash flow -- what this is for -- is unaffected by that.

        The rate is set from LAGGED production value, since the current period's is not yet
        known when taxes are computed. The realised transfer is logged so the two can be
        compared rather than assumed equal.

        Args:
            credits_by_industry: {industry index: credit in $ per YEAR}.
            steps_per_year: model steps per year, to convert to a per-step transfer.
        """
        base = getattr(self, "_itc_base_rates", None)
        rates = self.central_government.states["Taxes Less Subsidies Rates"]
        if base is None:
            base = self._itc_base_rates = np.array(rates, dtype=float, copy=True)
        # Start from the untouched rates each time, so credits never accumulate across
        # milestones -- the failure mode that made the capacity floor keep stale values.
        new_rates = np.array(base, copy=True)
        if not credits_by_industry:
            self.central_government.states["Taxes Less Subsidies Rates"] = new_rates
            return

        industry = np.asarray(self.firms.states["Industry"])
        prod = np.asarray(self.firms.ts.current("production"), dtype=float).ravel()
        price = np.asarray(self.firms.ts.current("price"), dtype=float).ravel()
        applied = {}
        for idx, credit_per_year in credits_by_industry.items():
            sel = industry == idx
            value = float((prod[sel] * price[sel]).sum())
            if not np.isfinite(value) or value <= 0.0 or credit_per_year <= 0.0:
                continue
            per_step = float(credit_per_year) / max(int(steps_per_year), 1)
            new_rates[idx] = base[idx] - per_step / value
            applied[idx] = (per_step, value, new_rates[idx])
        self.central_government.states["Taxes Less Subsidies Rates"] = new_rates
        if applied:
            logging.getLogger(__name__).info(
                "investment tax credit: %s",
                {i: {"per_step_$": round(c, 1), "prod_value": round(v, 1),
                     "net_rate": round(r, 6)} for i, (c, v, r) in applied.items()},
            )

    def wage_price_index(self) -> float:
        """The price index nominal wages are paid at (2026-10-30, opt-in partial indexation).

        Shipped: the current CPI, so a change in the price level reaches every pay cheque one
        for one within the quarter (real wages are set by the wage rule; a cheaper basket
        therefore leaves real income unchanged).  With ``wage_cpi_indexation`` = a in [0, 1)
        and ``wage_cpi_lag`` = L quarters set on the country (the linkage sets them after
        build / restore), wages are paid at a x CPI_t + (1 - a) x CPI_{t-L}: only the share a
        of a price-level change reaches wages within the quarter, the rest after L quarters,
        so a price cut raises real incomes for L quarters.  Used for employee income
        (expected and realised) and the firms' wage bill; social benefits stay on the CPI.
        """
        cpi_now = float(self.economy.ts.current("cpi")[0])
        a = getattr(self, "wage_cpi_indexation", None)
        if a is None or float(a) >= 1.0:
            return cpi_now
        lag = max(1, int(getattr(self, "wage_cpi_lag", 4) or 4))
        hist = self.economy.ts.historic("cpi")
        n = len(hist)
        cpi_lag = float(np.asarray(hist[max(0, n - 1 - lag)]).ravel()[0])
        return float(a) * cpi_now + (1.0 - float(a)) * cpi_lag

    def shallow_output(self) -> pd.DataFrame:
        """Create summary DataFrame of key economic indicators.

        Returns:
            pd.DataFrame: DataFrame containing main economic metrics
                (GDP, inflation, unemployment, etc.)
        """
        data_dict = {
            "Sales": self.firms.total_sales(),
            "Production": self.firms.total_production(),
            "Taxes Paid on Production": self.firms.total_taxes_paid_on_production(),
            "Used Input Costs": self.firms.total_used_input_costs(),
            "Bought Input Costs": self.firms.total_bought_input_costs(),
            "Operating Surplus": self.firms.total_operating_surplus(),
            "Wages": self.firms.total_wages(),
            "Inventory Changes": self.firms.total_inventory_change(),
            "Profits": self.firms.total_profits(),
            "Capital Bought": self.firms.total_capital_bought(),
            "Household Consumption": self.households.total_consumption(),
            # Total expected income of households by row (the income the consumption setter
            # splits the exogenous total by); the household reference-gap overlay reads it
            # from a reference run (2026-10-30).
            "Household Expected Income": self.households.ts.get_aggregate("expected_income"),
            "Government Consumption": self.government_entities.total_consumption(),
            "Taxes on Products": self.central_government.total_taxes(),
            "Imports": self.economy.total_imports(),
            "Exports": self.economy.total_exports(),
            "PPI": self.economy.total_ppi_inflation(),
            "CPI": self.economy.total_cpi_inflation(),
            "CFPI": self.economy.total_cfpi_inflation(),
            "Gross Output": self.firms.total_sales() + self.firms.total_taxes_paid_on_production(),
            "Unemployment Rate": self.economy.unemployment_rate(),
            "Consumption Expansion Loan Debt": self.households.consumption_loan_debt(),
            "Mortgage Debt": self.households.mortgage_debt(),
            "Central Bank Policy Rate": self.central_bank.ts.get_aggregate("policy_rate"),
            # GDP. The shallow summary carried none of the three measures, so provincial
            # GDP had to be reconstructed from components -- and the reconstruction is
            # exactly where mixed real/nominal units bite.
            "GDP Output": self.economy.ts.get_aggregate("gdp_output"),
            "GDP Expenditure": self.economy.ts.get_aggregate("gdp_expenditure"),
            "GDP Income": self.economy.ts.get_aggregate("gdp_income"),
            # NAMING TRAP, preserved for compatibility: the "CPI" key above is the price
            # LEVEL (economy.ts.cpi), not a rate, despite coming from a method called
            # `total_cpi_inflation`. The rate is a separate series and is added here
            # explicitly so nobody has to know that.
            "CPI Inflation Rate": self.economy.ts.get_aggregate("cpi_inflation"),
            "PPI Inflation Rate": self.economy.ts.get_aggregate("ppi_inflation"),
        }

        # Real GDP by DOUBLE DEFLATION: real value added = real gross output minus real
        # intermediate inputs, and the GDP deflator is nominal value added over that.
        #
        # This previously deflated nominal GDP by the CPI, which is wrong whenever consumer
        # prices and value-added prices diverge -- and under an energy transition they do,
        # in opposite directions. Higher input prices compress nominal value added AND
        # raise consumer prices, so CPI-deflation counted the same shock twice. Measured on
        # the 2050 CER runs: Net-zero real gross output was +8.1% and every province's real
        # output rose, yet CPI-deflation reported real GDP at -19.9% nationally and -64.2%
        # for New Brunswick. Double deflation gives +7.7% and +8.8%. The reported figure was
        # 88% price index and 12% economics, and it inverted the sign of the headline
        # result.
        #
        # Double deflation needs no choice of price index, which is the point: it is the
        # national-accounts standard for exactly this reason. Real quantities here are in
        # base-year prices (initial prices ~1 across industries), so the two sums are
        # commensurable and their difference is constant-price value added.
        #
        # The deflator is applied to all three measures so Output, Expenditure and Income
        # stay comparable; it is exported as `GDP Deflator` so the derivation is auditable.
        # `CPI` is still exported, so the old CPI-deflated series can be reconstructed by
        # anyone who wants it -- but it should not be called real GDP.
        # VALUATION BASIS. The deflator's numerator is nominal GROSS VALUE ADDED, not
        # nominal GDP. Nominal GDP nets out taxes on production and adds taxes on products
        # and rent (see `compute_gdp`), so dividing it by a value-added-only denominator
        # would put those wedges in the numerator alone. That is harmless only while the
        # wedge is a stable share of GDP, and it is not: net product taxes reach 14.3% of
        # GDP under Net-zero against 12.3% under Current Measures, because carbon revenue
        # is scenario-dependent. Mixing the bases understated Net-zero's 2050 real GDP by
        # 1.5pp (+7.7% instead of +9.2%), with no material effect before 2040.
        #
        # Both sides use the same series `compute_gdp` uses for its first two terms --
        # gross output at current prices and USED intermediate consumption -- so the
        # deflator is exactly the price of value added on the producers'-price, used
        # basis. `used_intermediate_inputs` (real) pairs with `used_intermediate_inputs_costs`
        # (nominal); the BOUGHT series would differ by input inventory change and would not
        # match the GDP identity.
        #
        # Taxes and rent are then deflated implicitly at the value-added rate when the
        # index is applied to nominal GDP. Deflating net product taxes by the taxed
        # products' own price indices would be more rigorous, but needs a deflator choice
        # per component and is well beyond what this diagnostic export warrants.
        try:
            production = np.asarray(self.firms.ts.historic("production"), dtype=float)
            price = np.asarray(self.firms.ts.historic("price"), dtype=float)
            used = np.asarray(self.firms.ts.historic("used_intermediate_inputs"), dtype=float)
            used_cost = np.asarray(
                self.firms.ts.historic("used_intermediate_inputs_costs"), dtype=float
            )
            n = min(len(production), len(price), len(used), len(used_cost))

            real_output = np.nansum(production[:n].reshape(n, -1), axis=1)
            real_intermediates = np.nansum(used[:n].reshape(n, -1), axis=1)
            nominal_output = np.nansum((price[:n] * production[:n]).reshape(n, -1), axis=1)
            nominal_intermediates = np.nansum(used_cost[:n].reshape(n, -1), axis=1)

            real_va = real_output - real_intermediates
            nominal_va = nominal_output - nominal_intermediates

            m = n
            deflator = np.full(m, np.nan)
            np.divide(nominal_va, real_va, out=deflator,
                      where=(real_va > 0) & (nominal_va > 0))

            if m and np.isfinite(deflator[0]) and deflator[0] > 0:
                index = deflator / deflator[0]
                # Pad to the length of the other columns, which is set by the GDP series,
                # NOT by the firm histories used to build the deflator -- they can differ
                # by a step and a short column would misalign the exported frame.
                target_len = len(np.asarray(data_dict["GDP Output"], dtype=float).ravel())
                data_dict["GDP Deflator"] = np.concatenate(
                    [index[:target_len], np.full(max(0, target_len - m), np.nan)]
                )
                for measure in ("Output", "Expenditure", "Income"):
                    nom = np.asarray(data_dict[f"GDP {measure}"], dtype=float).ravel()
                    k = min(len(nom), m)
                    real = np.full(len(nom), np.nan)
                    # NaN, not zero, where the deflator is undefined. Real value added is
                    # non-positive in a thin province whose real intermediate inputs exceed
                    # its real gross output (observed for PEI), which is not economically
                    # meaningful; a zero there would read as a measurement rather than as
                    # missing data.
                    real[:k] = np.divide(nom[:k], index[:k], out=np.full(k, np.nan),
                                         where=index[:k] > 0)
                    data_dict[f"GDP {measure} Real"] = real
        except Exception:  # noqa: BLE001 - derived series must not break the export
            pass

        if self.add_emissions:
            data_dict["Firm Input Emissions"] = self.firms.get_total_inputs_emissions()
            data_dict["Firm Capital Emissions"] = self.firms.get_total_capital_emissions()
            data_dict["Household Consumption Emissions"] = self.households.consumption_emissions()
            data_dict["Household Investment Emissions"] = self.households.investment_emissions()
            data_dict["Government Emissions"] = self.government_entities.emissions()
            for input_name in ["Coal", "Gas", "Oil", "Refined Products"]:
                input_rename = input_name.replace(" ", "_").lower()
                data_dict[f"Firm Input Emissions {input_name}"] = self.firms.get_disaggregated_input_emissions(
                    input_rename
                )
                data_dict[f"Firm Capital Emissions {input_name}"] = self.firms.get_disaggregated_capital_emissions(
                    input_rename
                )
                data_dict[f"Household Consumption Emissions {input_name}"] = (
                    self.households.disaggregated_consumption_emissions(input_rename)
                )
                data_dict[f"Household Investment Emissions {input_name}"] = (
                    self.households.disaggregated_investment_emissions(input_rename)
                )
                data_dict[f"Government Emissions {input_name}"] = self.government_entities.disaggregated_emissions(
                    input_rename
                )

        return pd.DataFrame(data_dict)

    def gdp_debug_output(self) -> pd.DataFrame:
        """Create detailed DataFrame of GDP components for debugging.

        This method creates a comprehensive DataFrame containing all three GDP measures
        (output, expenditure, and income approaches) along with their constituent components.
        This is useful for debugging when the three measures don't match.

        Returns:
            pd.DataFrame: DataFrame containing GDP measures and their components
        """
        housing_scope = lambda values: np.zeros_like(values) if self.housing_services_in_household_io else values
        data_dict = {
            # GDP Output Approach Components
            "GDP_Output": self.economy.ts.get_aggregate("gdp_output"),
            "+Total_Output": self.economy.ts.get_aggregate("total_output"),
            "-Total_Intermediate_Consumption": self.economy.ts.get_aggregate("total_intermediate_consumption"),
            "+Taxes_on_Products": self.central_government.ts.get_aggregate("taxes_on_products"),
            "-Taxes_on_Production": self.central_government.ts.get_aggregate("taxes_production"),
            "+Total_Real_Rent_Paid": housing_scope(self.economy.ts.get_aggregate("total_real_rent_paid")),
            "+Total_Imputed_Rent_Paid": housing_scope(self.economy.ts.get_aggregate("total_imp_rent_paid")),
            # GDP Expenditure Approach Components
            "GDP_Expenditure": self.economy.ts.get_aggregate("gdp_expenditure"),
            "+Household_Consumption": self.households.ts.get_aggregate("total_consumption"),
            "+Government_Consumption": self.government_entities.ts.get_aggregate("total_consumption"),
            "+Changes_in_Inventories": self.firms.ts.get_aggregate("total_inventory_change"),
            "+Gross_Fixed_Capital_Formation": self.economy.ts.get_aggregate("total_gross_fixed_capital_formation"),
            "+Exports": self.economy.ts.get_aggregate("total_exports"),
            "-Imports": self.economy.ts.get_aggregate("total_imports"),
            "+Rent_Paid": housing_scope(self.economy.ts.get_aggregate("total_real_rent_paid")),
            "+Rent_Imputed": housing_scope(self.economy.ts.get_aggregate("total_imp_rent_paid")),
            # GDP Income Approach Components
            "GDP_Income": self.economy.ts.get_aggregate("gdp_income"),
            "+Operating_Surplus": self.firms.ts.get_aggregate("gross_operating_surplus_mixed_income"),
            "+Wages": self.firms.ts.get_aggregate("total_wage"),
            "+Rent_Received": housing_scope(self.economy.ts.get_aggregate("total_real_rent_rec")),
            "+Central_Government_Rent_Received": housing_scope(self.central_government.ts.get_aggregate("total_rent_received")),
            "+Central_Government_Rental_Taxes": housing_scope(self.central_government.ts.get_aggregate("taxes_rental_income")),
            "+Central_Government_Product_Taxes": self.central_government.ts.get_aggregate("taxes_on_products"),
            # Additional Value Added Components
            "Total_Gross_Value_Added": self.economy.ts.get_aggregate("total_gross_value_added"),
            "Total_Gross_Value_Added_A": self.economy.ts.get_aggregate("total_gross_value_added_a"),
            "Total_Gross_Value_Added_BCDE": self.economy.ts.get_aggregate("total_gross_value_added_bcde"),
            "Total_Gross_Value_Added_C": self.economy.ts.get_aggregate("total_gross_value_added_c"),
            "Total_Gross_Value_Added_F": self.economy.ts.get_aggregate("total_gross_value_added_f"),
            "Total_Gross_Value_Added_GHIJKLMNOPQRSTU": self.economy.ts.get_aggregate(
                "total_gross_value_added_ghijklmnopqrstu"
            ),
            "Total_Gross_Value_Added_GHI": self.economy.ts.get_aggregate("total_gross_value_added_ghi"),
            "Total_Gross_Value_Added_J": self.economy.ts.get_aggregate("total_gross_value_added_j"),
            "Total_Gross_Value_Added_K": self.economy.ts.get_aggregate("total_gross_value_added_k"),
            "Total_Gross_Value_Added_L": self.economy.ts.get_aggregate("total_gross_value_added_l"),
            "Total_Gross_Value_Added_MN": self.economy.ts.get_aggregate("total_gross_value_added_mn"),
            "Total_Gross_Value_Added_OPQ": self.economy.ts.get_aggregate("total_gross_value_added_opq"),
            "Total_Gross_Value_Added_RSTU": self.economy.ts.get_aggregate("total_gross_value_added_rstu"),
        }

        data_dict["Memo_Real_Rent_Paid"] = self.economy.ts.get_aggregate("total_real_rent_paid")
        data_dict["Memo_Imputed_Rent_Paid"] = self.economy.ts.get_aggregate("total_imp_rent_paid")
        return pd.DataFrame(data_dict)

    @property
    def gdp_components_df(self) -> pd.DataFrame:
        """Create detailed DataFrame of GDP components for debugging.

        This property creates a comprehensive DataFrame containing all three GDP measures
        (output, expenditure, and income approaches) along with their constituent components.
        This is useful for debugging when the three measures don't match.

        Returns:
            pd.DataFrame: DataFrame containing GDP measures and their components
        """
        housing_scope = lambda values: np.zeros_like(values) if self.housing_services_in_household_io else values
        data_dict = {
            # GDP Output Approach Components
            "GDP_Output": self.economy.ts.get_aggregate("gdp_output"),
            "+Total_Output": self.economy.ts.get_aggregate("total_output"),
            "-Total_Intermediate_Consumption": self.economy.ts.get_aggregate("total_intermediate_consumption"),
            "+Taxes_on_Products": self.central_government.ts.get_aggregate("taxes_on_products"),
            "-Taxes_on_Production": self.central_government.ts.get_aggregate("taxes_production"),
            "+Total_Real_Rent_Paid": housing_scope(self.economy.ts.get_aggregate("total_real_rent_paid")),
            "+Total_Imputed_Rent_Paid": housing_scope(self.economy.ts.get_aggregate("total_imp_rent_paid")),
            # GDP Expenditure Approach Components
            "GDP_Expenditure": self.economy.ts.get_aggregate("gdp_expenditure"),
            "+Household_Consumption": self.households.ts.get_aggregate("total_consumption"),
            "+Government_Consumption": self.government_entities.ts.get_aggregate("total_consumption"),
            "+Changes_in_Inventories": self.firms.ts.get_aggregate("total_inventory_change"),
            "+Gross_Fixed_Capital_Formation": self.economy.ts.get_aggregate("total_gross_fixed_capital_formation"),
            "+Exports": self.economy.ts.get_aggregate("total_exports"),
            "-Imports": self.economy.ts.get_aggregate("total_imports"),
            "+Rent_Paid": housing_scope(self.economy.ts.get_aggregate("total_real_rent_paid")),
            "+Rent_Imputed": housing_scope(self.economy.ts.get_aggregate("total_imp_rent_paid")),
            # GDP Income Approach Components
            "GDP_Income": self.economy.ts.get_aggregate("gdp_income"),
            "+Operating_Surplus": self.firms.ts.get_aggregate("gross_operating_surplus_mixed_income"),
            "+Wages": self.firms.ts.get_aggregate("total_wage"),
            "+Rent_Received": housing_scope(self.economy.ts.get_aggregate("total_real_rent_rec")),
            "+Central_Government_Rent_Received": housing_scope(self.central_government.ts.get_aggregate("total_rent_received")),
            "+Central_Government_Rental_Taxes": housing_scope(self.central_government.ts.get_aggregate("taxes_rental_income")),
            "+Central_Government_Product_Taxes": self.central_government.ts.get_aggregate("taxes_on_products"),
            # Additional Value Added Components
            "Total_Gross_Value_Added": self.economy.ts.get_aggregate("total_gross_value_added"),
            "Total_Gross_Value_Added_A": self.economy.ts.get_aggregate("total_gross_value_added_a"),
            "Total_Gross_Value_Added_BCDE": self.economy.ts.get_aggregate("total_gross_value_added_bcde"),
            "Total_Gross_Value_Added_C": self.economy.ts.get_aggregate("total_gross_value_added_c"),
            "Total_Gross_Value_Added_F": self.economy.ts.get_aggregate("total_gross_value_added_f"),
            "Total_Gross_Value_Added_GHIJKLMNOPQRSTU": self.economy.ts.get_aggregate(
                "total_gross_value_added_ghijklmnopqrstu"
            ),
            "Total_Gross_Value_Added_GHI": self.economy.ts.get_aggregate("total_gross_value_added_ghi"),
            "Total_Gross_Value_Added_J": self.economy.ts.get_aggregate("total_gross_value_added_j"),
            "Total_Gross_Value_Added_K": self.economy.ts.get_aggregate("total_gross_value_added_k"),
            "Total_Gross_Value_Added_L": self.economy.ts.get_aggregate("total_gross_value_added_l"),
            "Total_Gross_Value_Added_MN": self.economy.ts.get_aggregate("total_gross_value_added_mn"),
            "Total_Gross_Value_Added_OPQ": self.economy.ts.get_aggregate("total_gross_value_added_opq"),
            "Total_Gross_Value_Added_RSTU": self.economy.ts.get_aggregate("total_gross_value_added_rstu"),
        }

        data_dict["Memo_Real_Rent_Paid"] = self.economy.ts.get_aggregate("total_real_rent_paid")
        data_dict["Memo_Imputed_Rent_Paid"] = self.economy.ts.get_aggregate("total_imp_rent_paid")
        return pd.DataFrame(data_dict)

    @property
    def n_individuals(self) -> int:
        """int: Total number of individual agents in the economy."""
        return self.individuals.n_individuals
