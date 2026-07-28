from typing import Tuple, List
import pandas as pd


def validate_telco_data(df) -> Tuple[bool, List[str]]:
    """
    Comprehensive data validation for Telco Customer Churn dataset using Great Expectations.
    
    This function implements critical data quality checks that must pass before model training.
    It validates data integrity, business logic constraints, and statistical properties
    that the ML model expects.
    
    """
    print("🔍 Starting data validation with Great Expectations-compatible checks...")
    failed_expectations: List[str] = []
    total_checks = 0
    passed_checks = 0

    def record(success: bool, expectation_name: str) -> None:
        nonlocal total_checks, passed_checks
        total_checks += 1
        if success:
            passed_checks += 1
        else:
            failed_expectations.append(expectation_name)

    def column_exists(col: str) -> bool:
        return col in df.columns

    def expect_values_in_set(col: str, valid_set: set) -> bool:
        if not column_exists(col):
            return False
        values = set(df[col].dropna().astype(str).str.strip().unique())
        return values.issubset(valid_set)

    def expect_between(col: str, min_value=None, max_value=None) -> bool:
        if not column_exists(col):
            return False
        series = pd.to_numeric(df[col], errors="coerce")
        # Match Great Expectations behavior: nulls are ignored by range checks.
        valid = series.dropna()
        if valid.empty:
            return False
        ok = pd.Series(True, index=valid.index)
        if min_value is not None:
            ok &= valid >= min_value
        if max_value is not None:
            ok &= valid <= max_value
        return bool(ok.all())

    print("   📋 Validating schema and required columns...")
    for col in [
        "customerID", "gender", "Partner", "Dependents", "PhoneService",
        "InternetService", "Contract", "tenure", "MonthlyCharges", "TotalCharges"
    ]:
        record(column_exists(col), "expect_column_to_exist")
    record(column_exists("customerID") and df["customerID"].notna().all(), "expect_column_values_to_not_be_null")

    print("   💼 Validating business logic constraints...")
    record(expect_values_in_set("gender", {"Male", "Female"}), "expect_column_values_to_be_in_set")
    record(expect_values_in_set("Partner", {"Yes", "No"}), "expect_column_values_to_be_in_set")
    record(expect_values_in_set("Dependents", {"Yes", "No"}), "expect_column_values_to_be_in_set")
    record(expect_values_in_set("PhoneService", {"Yes", "No"}), "expect_column_values_to_be_in_set")
    record(expect_values_in_set("Contract", {"Month-to-month", "One year", "Two year"}), "expect_column_values_to_be_in_set")
    record(expect_values_in_set("InternetService", {"DSL", "Fiber optic", "No"}), "expect_column_values_to_be_in_set")

    print("   📊 Validating numeric ranges and business constraints...")
    record(expect_between("tenure", min_value=0), "expect_column_values_to_be_between")
    record(expect_between("MonthlyCharges", min_value=0), "expect_column_values_to_be_between")
    record(expect_between("TotalCharges", min_value=0), "expect_column_values_to_be_between")

    print("   📈 Validating statistical properties...")
    record(expect_between("tenure", min_value=0, max_value=120), "expect_column_values_to_be_between")
    record(expect_between("MonthlyCharges", min_value=0, max_value=200), "expect_column_values_to_be_between")
    record(column_exists("tenure") and df["tenure"].notna().all(), "expect_column_values_to_not_be_null")
    record(column_exists("MonthlyCharges") and df["MonthlyCharges"].notna().all(), "expect_column_values_to_not_be_null")

    print("   🔗 Validating data consistency...")
    if column_exists("TotalCharges") and column_exists("MonthlyCharges"):
        total_charges = pd.to_numeric(df["TotalCharges"], errors="coerce")
        monthly_charges = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        valid_rows = total_charges.notna() & monthly_charges.notna()
        if valid_rows.any():
            consistency_ratio = (total_charges[valid_rows] >= monthly_charges[valid_rows]).mean()
            record(consistency_ratio >= 0.95, "expect_column_pair_values_A_to_be_greater_than_B")
        else:
            record(False, "expect_column_pair_values_A_to_be_greater_than_B")
    else:
        record(False, "expect_column_pair_values_A_to_be_greater_than_B")

    is_success = len(failed_expectations) == 0
    failed_checks = total_checks - passed_checks
    if is_success:
        print(f"✅ Data validation PASSED: {passed_checks}/{total_checks} checks successful")
    else:
        print(f"❌ Data validation FAILED: {failed_checks}/{total_checks} checks failed")
        print(f"   Failed expectations: {failed_expectations}")

    return is_success, failed_expectations
