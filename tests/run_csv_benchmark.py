"""Reproducible 10-CSV domain evaluation suite for Sentinel (no running server required)."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csv_analyzer import analyze_csv_statement  # noqa: E402


def make_csv(
    headers: List[str],
    n_normal: int,
    n_fraud: int,
    seed: int,
    normal_fn: Callable[[np.random.Generator, int], List],
    fraud_fn: Callable[[np.random.Generator, int], List],
) -> str:
    rng = np.random.default_rng(seed)
    rows = [normal_fn(rng, i) + [0] for i in range(n_normal)] + [
        fraud_fn(rng, i) + [1] for i in range(n_fraud)
    ]
    perm = rng.permutation(len(rows))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers + ["is_fraud"])
    writer.writerows([rows[i] for i in perm])
    return buf.getvalue()


def build_ten_suites() -> List[Tuple[str, str]]:
    return [
        (
            "test_01_personal_upi.csv",
            make_csv(
                ["Date", "Channel", "Merchant", "Amount_INR", "Velocity_1h", "Device_New"],
                34,
                6,
                101,
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d} {int(rng.integers(9,21)):02d}:15:00",
                    "UPI",
                    str(rng.choice(["Swiggy", "DMart", "Metro", "Pharmacy"])),
                    round(float(rng.uniform(120, 1950)), 2),
                    1,
                    0,
                ],
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d} 03:{int(rng.integers(10,55)):02d}:00",
                    "IMPS_INTL",
                    "UNKNOWN_WIRE_PAY",
                    round(float(rng.uniform(85000, 320000)), 2),
                    int(rng.integers(5, 11)),
                    1,
                ],
            ),
        ),
        (
            "test_02_corp_treasury_50L.csv",
            make_csv(
                ["Timestamp", "CostCenter", "Vendor", "Debit_INR", "Balance_INR", "OffHours"],
                30,
                5,
                102,
                lambda rng, i: [
                    f"2026-10-{(i % 25)+1:02d} {int(rng.integers(10,18)):02d}:00:00",
                    "Ops",
                    str(rng.choice(["CloudVendor", "OfficeLease", "Logistics", "Payroll"])),
                    round(float(rng.uniform(4500, 48000)), 2),
                    round(float(rng.uniform(1800000, 2600000)), 2),
                    0,
                ],
                lambda rng, i: [
                    f"2026-10-{(i % 25)+1:02d} 02:30:00",
                    "Treasury",
                    "SHELL_HOLDING_WIRE",
                    5000000.0 if i == 0 else round(float(rng.uniform(1200000, 4800000)), 2),
                    round(float(rng.uniform(-3500000, -500000)), 2),
                    1,
                ],
            ),
        ),
        (
            "test_03_ecommerce_card_testing.csv",
            make_csv(
                ["OrderDate", "Category", "Order_INR", "Items", "Attempts_15m", "Foreign_IP"],
                36,
                6,
                103,
                lambda rng, i: [
                    f"2026-12-{(i % 27)+1:02d} {int(rng.integers(8,22)):02d}:20:00",
                    str(rng.choice(["Apparel", "Books", "Home", "Grocery"])),
                    round(float(rng.uniform(499, 4200)), 2),
                    int(rng.integers(1, 4)),
                    1,
                    0,
                ],
                lambda rng, i: [
                    f"2026-12-{(i % 27)+1:02d} 03:45:00",
                    "Digital_GiftCard",
                    round(float(rng.uniform(45000, 195000)), 2),
                    int(rng.integers(12, 30)),
                    int(rng.integers(8, 18)),
                    1,
                ],
            ),
        ),
        (
            "test_04_balance_sheet_pnl.csv",
            make_csv(
                ["Period", "Unit", "Revenue_INR", "Expense_INR", "Net_Cash_INR", "AuditTag"],
                28,
                4,
                104,
                lambda rng, i: [
                    f"2026-{(i % 12)+1:02d}-28",
                    "Retail-North",
                    (rev := round(float(rng.uniform(820000, 960000)), 2)),
                    (exp := round(float(rng.uniform(510000, 620000)), 2)),
                    round(rev - exp, 2),
                    "Regular",
                ],
                lambda rng, i: [
                    f"2026-{(i % 12)+1:02d}-28",
                    "WriteOff-Ops",
                    round(float(rng.uniform(90000, 210000)), 2),
                    round(float(rng.uniform(2400000, 4200000)), 2),
                    round(float(rng.uniform(-4000000, -2200000)), 2),
                    "Anomaly_Adj",
                ],
            ),
        ),
        (
            "test_05_crypto_exchange.csv",
            make_csv(
                ["Time", "Asset", "Withdraw_INR", "Wallet_Age_Days", "Distance_km", "NewDevice"],
                32,
                6,
                105,
                lambda rng, i: [
                    f"2026-11-{(i % 20)+1:02d} {int(rng.integers(10,21)):02d}:00:00",
                    str(rng.choice(["BTC", "ETH", "USDC"])),
                    round(float(rng.uniform(1500, 18000)), 2),
                    int(rng.integers(180, 900)),
                    round(float(rng.uniform(1, 25)), 1),
                    0,
                ],
                lambda rng, i: [
                    f"2026-11-{(i % 20)+1:02d} 02:15:00",
                    "USDT_BRIDGE",
                    round(float(rng.uniform(350000, 2800000)), 2),
                    int(rng.integers(0, 3)),
                    round(float(rng.uniform(2200, 8500)), 1),
                    1,
                ],
            ),
        ),
        (
            "test_06_payroll_vendors.csv",
            make_csv(
                ["InvoiceDate", "Department", "Invoice_INR", "HoursBilled", "DuplicateCount"],
                30,
                5,
                106,
                lambda rng, i: [
                    f"2026-09-{(i % 28)+1:02d}",
                    str(rng.choice(["Engineering", "Design", "Support"])),
                    round(float(rng.uniform(12000, 55000)), 2),
                    int(rng.integers(20, 80)),
                    0,
                ],
                lambda rng, i: [
                    f"2026-09-{(i % 28)+1:02d}",
                    "ShellVendor_Consult",
                    round(float(rng.uniform(450000, 1600000)), 2),
                    int(rng.integers(400, 950)),
                    int(rng.integers(3, 8)),
                ],
            ),
        ),
        (
            "test_07_travel_cards.csv",
            make_csv(
                ["Date", "AirlineOrHotel", "Spend_INR", "KmFromLastSwipe", "IntlFlag", "Hour"],
                32,
                6,
                107,
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d}",
                    str(rng.choice(["IndiGo", "TajHotels", "UberCorp"])),
                    round(float(rng.uniform(900, 14500)), 2),
                    round(float(rng.uniform(2, 350)), 1),
                    0,
                    int(rng.integers(8, 21)),
                ],
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d}",
                    "OFFSHORE_LUXURY_AIR",
                    round(float(rng.uniform(180000, 720000)), 2),
                    round(float(rng.uniform(4500, 11500)), 1),
                    1,
                    int(rng.choice([1, 2, 3, 23])),
                ],
            ),
        ),
        (
            "test_08_pos_terminals.csv",
            make_csv(
                ["Date", "MerchantType", "Swipe_INR", "Swipes_10m", "PIN_Failed", "Dist_km"],
                36,
                6,
                108,
                lambda rng, i: [
                    f"2026-12-{(i % 26)+1:02d} 14:10:00",
                    str(rng.choice(["Groceries", "Fuel", "Cafe", "Pharmacy"])),
                    round(float(rng.uniform(180, 3800)), 2),
                    1,
                    0,
                    round(float(rng.uniform(0.5, 14.0)), 1),
                ],
                lambda rng, i: [
                    f"2026-12-{(i % 26)+1:02d} 03:20:00",
                    "Jewelry_POS_Clone",
                    round(float(rng.uniform(95000, 480000)), 2),
                    int(rng.integers(6, 15)),
                    int(rng.integers(2, 5)),
                    round(float(rng.uniform(900, 4200)), 1),
                ],
            ),
        ),
        (
            "test_09_saas_billing.csv",
            make_csv(
                ["Date", "Plan", "Charge_INR", "Refund_INR", "Seats", "API_Key_Abuse"],
                30,
                5,
                109,
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d}",
                    str(rng.choice(["Pro", "Team", "Starter"])),
                    round(float(rng.uniform(999, 12000)), 2),
                    0.0,
                    int(rng.integers(1, 10)),
                    0,
                ],
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d}",
                    "Enterprise_Abuse",
                    round(float(rng.uniform(150000, 580000)), 2),
                    round(float(rng.uniform(140000, 560000)), 2),
                    int(rng.integers(80, 250)),
                    1,
                ],
            ),
        ),
        (
            "test_10_noisy_subtle_stress.csv",
            make_csv(
                ["Date", "Note", "Debit_Text", "Balance_Text", "RiskScoreHint", "Intl"],
                28,
                8,
                110,
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d}",
                    str(rng.choice(["Grocery Run", "Metro Pass", "Bookstore", "Dinner"])),
                    f"₹{round(float(rng.uniform(250, 4200)), 2):,.2f}",
                    f"₹{round(float(rng.uniform(140000, 210000)), 2):,.2f}",
                    round(float(rng.uniform(0.02, 0.25)), 2),
                    0,
                ],
                lambda rng, i: [
                    f"2026-11-{(i % 28)+1:02d}",
                    "Subtle Intl Burst" if i < 3 else "Large Wire Overdraft",
                    f"(₹{round(float(rng.uniform(18000, 42000) if i < 3 else rng.uniform(320000, 1450000)), 2):,.2f})",
                    f"(₹{round(float(rng.uniform(50000, 950000)), 2):,.2f})",
                    round(float(rng.uniform(0.65, 0.96)), 2),
                    1,
                ],
            ),
        ),
    ]


def run_benchmark(threshold: float = 0.70) -> list[dict]:
    suites = build_ten_suites()
    results = []
    for idx, (fname, csv_text) in enumerate(suites, start=1):
        data = analyze_csv_statement(
            csv_text=csv_text,
            filename=fname,
            threshold=threshold,
            contamination=0.14,
            epochs=30,
            seed=42 + idx,
        )
        ev = data["summary"]["labeled_eval"]["ensemble"]
        cm = ev["confusion_matrix"]
        n = data["row_count"]
        right = cm["tp"] + cm["tn"]
        wrong = cm["fp"] + cm["fn"]
        results.append(
            {
                "run": idx,
                "filename": fname,
                "rows": n,
                "right": right,
                "wrong": wrong,
                "accuracy_pct": round(right / n * 100, 2),
                "error_pct": round(wrong / n * 100, 2),
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm["tn"],
                "pr_auc": ev["pr_auc"],
            }
        )
    return results


if __name__ == "__main__":
    out = run_benchmark(threshold=0.70)
    print(json.dumps(out, indent=2))
