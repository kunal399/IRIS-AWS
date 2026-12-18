"""Module for feature engineering functions used in the demand prediction model.

This module contains functions to extract and generate features from time series data
for the short call demand prediction model. Features include temporal components
(day of week, month, etc.), holiday indicators, and timezone information.

All feature generation functions modify dataframes in-place to improve efficiency.
"""

import pandas as pd
from holidays import CountryHoliday  # For US holiday detection

# Base to timezone mapping
BASE_TO_TIMEZONE_MAP = {
    "ATL": "Eastern",
    "NYC": "Eastern",
    "DTW": "Eastern",
    "SLC": "Mountain",
    "MSP": "Central",
    "LAX": "Pacific",
    "SEA": "Pacific",
    "BOS": "Eastern",
}


def generate_day_of_week_feature_inplace(dataframe: pd.DataFrame) -> None:
    """Generate day of week feature and add it to the dataframe in-place.

    Extracts the day of week (0=Monday, 6=Sunday) from the date column
    and adds it as an integer feature for temporal modeling.

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding a 'dow' column.
    """
    dataframe["dow"] = dataframe["date"].dt.day_of_week.astype(int)


def generate_month_feature_inplace(dataframe: pd.DataFrame) -> None:
    """Generate month feature and add it to the dataframe in-place.

    Extracts the month (1-12) from the date column for seasonal modeling.

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding a 'month' column.
    """
    dataframe["month"] = dataframe["date"].dt.month.astype(int)


def generate_quarter_feature_inplace(dataframe: pd.DataFrame) -> None:
    """Generate quarter feature and add it to the dataframe in-place.

    Extracts the quarter (1-4) from the date column for quarterly seasonal patterns.

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding a 'quarter' column.
    """
    dataframe["quarter"] = dataframe["date"].dt.quarter.astype(int)


def generate_week_of_year_feature_inplace(dataframe: pd.DataFrame) -> None:
    """Generate week of year feature and add it to the dataframe in-place.

    Extracts the ISO week number (1-53) from the date column for weekly patterns.

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding a 'woy' column.
    """
    dataframe["woy"] = dataframe["date"].dt.isocalendar().week.astype(int)


def generate_weekend_flag_inplace(dataframe: pd.DataFrame) -> None:
    """Generate weekend indicator flag and add it to the dataframe in-place.

    Creates a binary indicator for weekend days (Saturday=5, Sunday=6).

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding a 'weekend_ind' column.
        The column contains 1 for weekends (Saturday, Sunday) and 0 otherwise.
    """
    dataframe["weekend_ind"] = dataframe["date"].dt.dayofweek.isin([5, 6]).astype(int)


def generate_holiday_flags_inplace(dataframe: pd.DataFrame) -> None:
    """Generate holiday-related indicator flags and add them to the dataframe in-place.

    Creates multiple binary indicators for US federal holidays and proximity to holidays.
    Uses observed holidays (e.g., if July 4th falls on weekend, observed on Monday/Friday).

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding multiple holiday indicator columns:
            - holiday_ind: 1 if date is a US holiday, 0 otherwise
            - within_2d_holiday_ind: 1 if date is within 2 days of a US holiday, 0 otherwise
            - within_3d_holiday_ind: 1 if date is within 3 days of a US holiday, 0 otherwise
            - within_7d_holiday_ind: 1 if date is within 7 days of a US holiday, 0 otherwise
    """
    unique_years = dataframe["date"].dt.year.unique()
    us_holidays = CountryHoliday(country="US", years=unique_years, observed=True)

    def _is_within_holiday_range(
        date: pd.Timestamp, holiday_list: CountryHoliday, days_range: int
    ) -> int:
        """Check if date is within specified range of any holiday.

        Args:
            date: Date to check
            holiday_list: Holiday calendar object
            days_range: Number of days before/after holiday to consider

        Returns:
            1 if within range, 0 otherwise
        """
        for offset in range(-days_range, days_range + 1):
            if date + pd.Timedelta(days=offset) in holiday_list:
                return 1
        return 0

    # Generate holiday indicators
    dataframe["holiday_ind"] = dataframe["date"].apply(
        lambda date: 1 if date in us_holidays else 0
    )
    dataframe["within_2d_holiday_ind"] = dataframe["date"].apply(
        lambda date: _is_within_holiday_range(date, us_holidays, 2)
    )
    dataframe["within_3d_holiday_ind"] = dataframe["date"].apply(
        lambda date: _is_within_holiday_range(date, us_holidays, 3)
    )
    dataframe["within_7d_holiday_ind"] = dataframe["date"].apply(
        lambda date: _is_within_holiday_range(date, us_holidays, 7)
    )


def generate_timezone_feature_inplace(dataframe: pd.DataFrame) -> None:
    """Generate timezone feature based on base code and add it to the dataframe in-place.

    Maps airport base codes to their corresponding US timezone names for temporal modeling.

    Args:
        dataframe: DataFrame containing a 'base' column with airport codes.

    Returns:
        None: Modifies the dataframe in-place by adding a 'timezone' column
        with timezone names (Eastern, Mountain, Central, Pacific) mapped from base codes.
    """
    # Use module-level timezone mapping
    dataframe["timezone"] = dataframe["base"].map(BASE_TO_TIMEZONE_MAP)


def generate_year_feature_inplace(dataframe: pd.DataFrame) -> None:
    """Generate year feature and add it to the dataframe in-place.

    Extracts the year number from the date column for yearly trends.

    Args:
        dataframe: DataFrame containing a 'date' column with datetime values.

    Returns:
        None: Modifies the dataframe in-place by adding a 'year' column.
    """
    dataframe["year"] = dataframe["date"].dt.year.astype(int)


def assemble_features(uuid_df: pd.DataFrame) -> pd.DataFrame:
    """Assemble all features from UUID dataframe for model input.

    This is the main feature engineering function that orchestrates the entire
    feature generation process. It extracts components from the UUID structure,
    generates temporal features, holiday indicators, and timezone information.

    The UUID format encodes critical information: 'date_fleet_seat_base_hourbin'
    - date: YYYY-MM-DD format
    - fleet: Aircraft type (e.g., '330', '320')
    - seat: Seat position ('A' for Captain, 'B' for First Officer)
    - base: Airport code (e.g., 'ATL', 'NYC')
    - hourbin: 4-hour time bin (0, 4, 8, 12, 16, 20)

    Args:
        uuid_df: DataFrame containing a 'uuid' column with format:
            'date_fleet_seat_base_hourbin'.

    Returns:
        Feature dataframe with extracted and generated features.
        The original 'uuid' and temporary 'date' columns are dropped from the result.
    """
    feature_df = uuid_df.copy()

    # Split UUID once to avoid repeated string operations
    uuid_components = feature_df["uuid"].str.split("_", expand=True)

    # Extract date for temporal features (will be dropped later)
    feature_df["date"] = pd.to_datetime(uuid_components[0])

    # Extract categorical features directly from UUID components
    feature_df["fleet"] = uuid_components[1]
    feature_df["seat"] = uuid_components[2]
    feature_df["base"] = uuid_components[3]
    feature_df["hour_bin"] = uuid_components[4].astype(int)

    # Generate temporal features
    generate_day_of_week_feature_inplace(feature_df)
    generate_month_feature_inplace(feature_df)
    generate_quarter_feature_inplace(feature_df)
    generate_week_of_year_feature_inplace(feature_df)
    generate_weekend_flag_inplace(feature_df)
    generate_holiday_flags_inplace(feature_df)
    generate_timezone_feature_inplace(feature_df)
    generate_year_feature_inplace(feature_df)

    # Remove temporary columns
    feature_df.drop(columns=["date", "uuid"], inplace=True)

    return feature_df
