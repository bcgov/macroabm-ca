"""
Output-based price system and Personal Income Tax module

This module implements policies for output-based price system and personal income taxation.
"""

from macromodel.policy.output_based_price_system_can import OutputBasedPriceSystemCAN
from macromodel.policy.personal_income_tax import (
    PersonalIncomeTaxCredit,
    PersonalIncomeTax, 
    PersonalIncomeTaxProtocol,
    ProgressiveRate, 
    FlatRate,
)

__all__ = [
    "OutputBasedPriceSystemCAN",
    "PersonalIncomeTaxCredit",
    "PersonalIncomeTax", 
    "PersonalIncomeTaxProtocol",
    "ProgressiveRate", 
    "FlatRate",
    ]
