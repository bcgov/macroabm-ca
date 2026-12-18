from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
import pandas as pd

class ConsumerTax():
    """Consumer tax credit policy."""
    def __init__(
            self, 
            rates: np.ndarray,
            scale: int, 
            increments_per_year: int,
            use_PST: bool,
            rates_timeseries: Optional[pd.DataFrame] = None,
        ):
        """Initialize a consumer tax credit policy.
        
        Attributes:
            rates (np.ndarray): Taxation rate for each industry
            scale (int): Scaling factor for population-based calculations
            increments_per_year (int): Timesteps per year
            rate_timeseries (pd.DataFrame): Rate timeseries for use by country.update_brackets()
            use_PST (bool): Toggle for alternative consumption tax calculation
                (Set to True for PST and False for VAT)
            rates_timeseries (Optional[pd.DataFrame]): Rates timeseries for updating to new timestep
        """

        # self._validate_rates(rates)     # TODO: create self._validate_rates()
        self.rates = rates
        self.scale = scale
        self.increments_per_year = increments_per_year
        self.use_PST= use_PST
        self.rates_timeseries = rates_timeseries

    @classmethod
    def from_pickled_class(
            cls,
            country_name: str,
            scale: int,
            increments_per_year: int,
            initial_year: int,
            use_PST: bool,
            sythetic_consumer_tax_rates: Optional[pd.DataFrame],
        ) -> "ConsumerTax":
        """Create a consumption tax instance from pickled synthetic  data.

        This class method initializes a consumption tax policy using pre-generated
        synthetic data, typically used for simulation or testing purposes.
        It handles data preprocessing and state initialization.

        Args:
            country_name: Name of the country/region
            scale (int): Scaling factor for population-based calculations
            increments_per_year (int): Timesteps per year
            initial_year (int): Year of simulation initialization
            use_PST (bool): Toggle for alternative consumption tax calculation
                (Set to True for PST and False for VAT)
            sythetic_consumer_tax_rates (Optional[pd.DataFrame]): Pre-generated synthetic rates data

        Returns:
            ConsumerTax: New consumption tax policy instance initialized with synthetic data
        """

        # Import PST rate timeseries 
        # TODO: Properly calculate effective PST rates for each industry (see https://fincsp.atlassian.net/browse/FREDA-455)
        consumer_tax_all = sythetic_consumer_tax_rates
        consumer_tax_country = consumer_tax_all[(consumer_tax_all['jurisdiction'] == 'CAN_BC')]          # NOTE: Temporarily assume all provinces follow BC rates     
        # consumer_tax_country = consumer_tax_all[(consumer_tax_all['jurisdiction'] == country_name)]    # TODO: Use once rates for all provinces are in consumer_tax-rates.csv 
        consumer_tax_country_year = consumer_tax_country.loc[[initial_year]] # pass index as list ensures dataframe (not a series) returned 

        return cls(
            rates = consumer_tax_country_year["rate"].values,
            scale = scale,
            increments_per_year = increments_per_year,
            use_PST = use_PST,
            rates_timeseries = consumer_tax_country,
        )   

    def get_rates(self) -> np.ndarray:
        """Return the taxation rates for this timestep
        
        Returns:
            np.ndarray: Taxation rates for each industry
        """
        return self.rates
    
    def set_rates(self, rates: np.ndarray) -> None:
        """Set the taxation rates for this timestep
                
        Attributes:
            rate (np.ndarray]): Taxation rates for each industry
        """
        self.rates = rates

    def iterate_policies(self, year:int) -> None:
        """Set consumer tax rates for a certain year.
                    
        Args:
            year (int): Year
        """

        if self.rates_timeseries is not None:
            rates_timeseries_year = self.rates_timeseries.loc[[year]] # pass index as list ensures dataframe (not a series) returned
        else:
            raise ValueError("self.consumer_tax.rates_timeseries is empty")

        rates = rates_timeseries_year["rate"].values
        self.set_rates(rates)