from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
pd.set_option("display.max_columns", None)

KEEP_COLS = [
    "loan_amnt", "loan_status", "funded_amnt", "funded_amnt_inv", "term", "int_rate",
    "installment", "grade", "sub_grade", "emp_length", "home_ownership",
    "annual_inc", "verification_status", "issue_d", "purpose", "addr_state",
    "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "initial_list_status", "collections_12_mths_ex_med",
    "mths_since_last_major_derog", "application_type", "acc_now_delinq",
    "tot_coll_amt", "tot_cur_bal", "open_acc_6m", "open_act_il", "open_il_12m",
    "open_il_24m", "mths_since_rcnt_il", "total_bal_il", "il_util",
    "open_rv_12m", "open_rv_24m", "max_bal_bc", "all_util", "total_rev_hi_lim",
    "inq_fi", "total_cu_tl", "inq_last_12m", "acc_open_past_24mths",
    "avg_cur_bal", "bc_open_to_buy", "bc_util", "chargeoff_within_12_mths",
    "delinq_amnt", "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc",
    "mths_since_recent_bc", "mths_since_recent_bc_dlq", "mths_since_recent_inq",
    "mths_since_recent_revol_delinq", "num_accts_ever_120_pd", "num_actv_bc_tl",
    "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl",
    "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats",
    "num_tl_120dpd_2m", "num_tl_30dpd", "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m", "pct_tl_nvr_dlq", "percent_bc_gt_75",
    "pub_rec_bankruptcies", "tax_liens", "tot_hi_cred_lim", "total_bal_ex_mort",
    "total_bc_limit", "total_il_high_credit_limit", "disbursement_method",
]

# Dropped columns (151 total in raw data → 82 kept in KEEP_COLS):
#
# Identifiers / non-predictive:
#   id, member_id, url, desc, emp_title, title, zip_code, policy_code
#
# Payment / balance leakage (only known after repayment begins):
#   out_prncp, out_prncp_inv, total_pymnt, total_pymnt_inv,
#   total_rec_prncp, total_rec_int, total_rec_late_fee,
#   last_pymnt_d, last_pymnt_amnt, next_pymnt_d
#
# Post-origination credit updates:
#   last_credit_pull_d, last_fico_range_high, last_fico_range_low
#
# Recovery leakage (only exists after charge-off):
#   recoveries, collection_recovery_fee
#
# Post-origination flag:
#   pymnt_plan
#
# Hardship program (post-origination):
#   hardship_flag, hardship_type, hardship_reason, hardship_status,
#   deferral_term, hardship_amount, hardship_start_date, hardship_end_date,
#   payment_plan_start_date, hardship_length, hardship_dpd,
#   hardship_loan_status, orig_projected_additional_accrued_interest,
#   hardship_payoff_balance_amount, hardship_last_payment_amount
#
# Settlement (post-origination):
#   debt_settlement_flag, debt_settlement_flag_date, settlement_status,
#   settlement_date, settlement_amount, settlement_percentage, settlement_term
#
# Joint / secondary applicant columns (mostly NaN for individual apps):
#   annual_inc_joint, dti_joint, verification_status_joint,
#   revol_bal_joint, sec_app_fico_range_low, sec_app_fico_range_high,
#   sec_app_earliest_cr_line, sec_app_inq_last_6mths, sec_app_mort_acc,
#   sec_app_open_acc, sec_app_revol_util, sec_app_open_act_il,
#   sec_app_num_rev_accts, sec_app_chargeoff_within_12_mths,
#   sec_app_collections_12_mths_ex_med, sec_app_mths_since_last_major_derog


def load_and_clean(raw_path):
    df = pd.read_csv(raw_path);

    # select important columns only
    df = df.loc[:, KEEP_COLS]

    # ignore Current and other non-finalized statuses
    valid_statuses = ["Fully Paid", "Charged Off", "Default"]
    df = df[df["loan_status"].isin(valid_statuses)].copy()

    # add target column, remove loan_status
    df["target"] = (df["loan_status"] != "Fully Paid").astype(int)
    df.drop(columns=["loan_status"])

    
    # process issue date and earliest credit lines
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")

    df["credit_history_months"] = ((df["issue_d"] - df["earliest_cr_line"]) / np.timedelta64(1, "D") / 30).astype(int)
    df["issue_year"] = df["issue_d"].dt.year
    df["issue_month"] = df["issue_d"].dt.month

    # remove issue_d and earliest_cr_line
    df.drop(columns=["issue_d", "earliest_cr_line"])


    # print(df.head(10))
    default_pct = df["target"].sum() / df.shape[0]
    # print(default_pct)

    return df





def split_data(df, seed=69):
    # 70% train, 30% temp
    train, temp = train_test_split(
        df, test_size = .30, random_state = seed, stratify=df["target"]
    )
    # 50% of temp (15%) is val, 15% is test
    val, test = train_test_split(temp, test_size = .50, random_state = seed, stratify=temp["target"])
    return train, val, test
    



if __name__ == "__main__":
    test_path = HERE / "archive" / "test.csv"
    raw_path = HERE / "archive" / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"
    df = load_and_clean(raw_path)
    print(df.shape)
    # train, val, test = split_data(df)

    # out_dir = HERE / "processed"
    # out_dir.mkdir(parents=True, exist_ok=True)
    # train.to_csv(out_dir / "train.csv", index=False)
    # val.to_csv(out_dir / "val.csv", index=False)
    # test.to_csv(out_dir / "test.csv", index=False)