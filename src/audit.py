"""T0 sanity audit — date ranges, nulls, PK/FK validity, constraint checks, sales reconcile."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2024-07-01")


def read(name: str, **kwargs) -> pd.DataFrame:
    """Read a CSV by relative path under data/."""
    return pd.read_csv(DATA / name, **kwargs)


def date_ranges(tables: dict[str, tuple[pd.DataFrame, list[str]]]) -> pd.DataFrame:
    rows = []
    for name, (df, date_cols) in tables.items():
        for col in date_cols:
            s = pd.to_datetime(df[col], errors="coerce")
            rows.append({
                "table": name,
                "column": col,
                "rows": len(df),
                "non_null": int(s.notna().sum()),
                "min_date": s.min(),
                "max_date": s.max(),
                "spans_test": bool((s >= TEST_START).any()),
                "max_in_test": bool((s >= TEST_START).any() and (s <= TEST_END).any()),
            })
    return pd.DataFrame(rows)


def null_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in tables.items():
        for col in df.columns:
            n = len(df)
            nulls = int(df[col].isna().sum())
            rows.append({"table": name, "column": col, "rows": n, "nulls": nulls,
                         "null_pct": round(100 * nulls / n, 4) if n else 0.0,
                         "dtype": str(df[col].dtype)})
    return pd.DataFrame(rows)


def pk_check(df: pd.DataFrame, pk: str | list[str], name: str) -> dict:
    cols = [pk] if isinstance(pk, str) else pk
    n = len(df)
    dup = int(df.duplicated(subset=cols).sum())
    return {"table": name, "pk": ",".join(cols), "rows": n, "duplicates": dup,
            "is_unique": dup == 0}


def fk_check(child: pd.DataFrame, child_col: str, parent: pd.DataFrame, parent_col: str,
             child_name: str, parent_name: str) -> dict:
    parent_keys = set(parent[parent_col].dropna().unique())
    child_vals = child[child_col].dropna()
    n_child = len(child_vals)
    orphan = int((~child_vals.isin(parent_keys)).sum())
    return {"child": child_name, "child_col": child_col,
            "parent": parent_name, "parent_col": parent_col,
            "child_rows": n_child, "orphans": orphan,
            "orphan_pct": round(100 * orphan / n_child, 4) if n_child else 0.0}


def main() -> None:
    print("Loading tables...")
    sales = read("Analytical/sales.csv")
    sample = read("Analytical/sample_submission.csv")
    customers = read("Master/customers.csv")
    geography = read("Master/geography.csv")
    products = read("Master/products.csv")
    promotions = read("Master/promotions.csv")
    inventory = read("Operational/inventory.csv")
    web_traffic = read("Operational/web_traffic.csv")
    orders = read("Transaction/orders.csv")
    order_items = read("Transaction/order_items.csv")
    payments = read("Transaction/payments.csv")
    shipments = read("Transaction/shipments.csv")
    returns = read("Transaction/returns.csv")
    reviews = read("Transaction/reviews.csv")

    all_tables = {
        "sales": sales, "sample_submission": sample,
        "customers": customers, "geography": geography,
        "products": products, "promotions": promotions,
        "inventory": inventory, "web_traffic": web_traffic,
        "orders": orders, "order_items": order_items,
        "payments": payments, "shipments": shipments,
        "returns": returns, "reviews": reviews,
    }
    print(f"Loaded: {[(n, len(d)) for n, d in all_tables.items()]}")

    # --- Date ranges
    date_map = {
        "sales": (sales, ["Date"]),
        "sample_submission": (sample, ["Date"]),
        "customers": (customers, ["signup_date"]),
        "promotions": (promotions, ["start_date", "end_date"]),
        "inventory": (inventory, ["snapshot_date"]),
        "web_traffic": (web_traffic, ["date"]),
        "orders": (orders, ["order_date"]),
        "shipments": (shipments, ["ship_date", "delivery_date"]),
        "returns": (returns, ["return_date"]),
        "reviews": (reviews, ["review_date"]),
    }
    dr = date_ranges(date_map)
    dr.to_csv(OUT / "date_ranges.csv", index=False)
    print("\n=== Date ranges ===")
    print(dr.to_string(index=False))

    # --- Null summary
    ns = null_summary(all_tables)
    ns.to_csv(OUT / "null_summary.csv", index=False)
    print("\n=== Top columns by null % ===")
    print(ns.sort_values("null_pct", ascending=False).head(20).to_string(index=False))

    # --- PK uniqueness
    pk_results = [
        pk_check(orders, "order_id", "orders"),
        pk_check(customers, "customer_id", "customers"),
        pk_check(geography, "zip", "geography"),
        pk_check(products, "product_id", "products"),
        pk_check(promotions, "promo_id", "promotions"),
        pk_check(returns, "return_id", "returns"),
        pk_check(reviews, "review_id", "reviews"),
        pk_check(payments, "order_id", "payments"),
        pk_check(shipments, "order_id", "shipments"),
        pk_check(inventory, ["snapshot_date", "product_id"], "inventory"),
        pk_check(sales, "Date", "sales"),
    ]
    pk_df = pd.DataFrame(pk_results)
    pk_df.to_csv(OUT / "pk_check.csv", index=False)
    print("\n=== PK uniqueness ===")
    print(pk_df.to_string(index=False))

    # --- FK validity
    fk_results = [
        fk_check(order_items, "order_id", orders, "order_id", "order_items", "orders"),
        fk_check(order_items, "product_id", products, "product_id", "order_items", "products"),
        fk_check(orders, "customer_id", customers, "customer_id", "orders", "customers"),
        fk_check(orders, "zip", geography, "zip", "orders", "geography"),
        fk_check(returns, "order_id", orders, "order_id", "returns", "orders"),
        fk_check(reviews, "order_id", orders, "order_id", "reviews", "orders"),
        fk_check(payments, "order_id", orders, "order_id", "payments", "orders"),
        fk_check(shipments, "order_id", orders, "order_id", "shipments", "orders"),
        fk_check(inventory, "product_id", products, "product_id", "inventory", "products"),
        fk_check(order_items, "promo_id", promotions, "promo_id", "order_items.promo_id", "promotions"),
        fk_check(order_items, "promo_id_2", promotions, "promo_id", "order_items.promo_id_2", "promotions"),
    ]
    fk_df = pd.DataFrame(fk_results)
    fk_df.to_csv(OUT / "fk_check.csv", index=False)
    print("\n=== FK validity ===")
    print(fk_df.to_string(index=False))

    # --- Constraint checks
    cons = []
    bad_price = (products["cogs"] >= products["price"]).sum()
    cons.append({"check": "products.cogs < price", "violations": int(bad_price),
                 "rows": len(products),
                 "ok": bool(bad_price == 0)})

    # shipments status -- shipments table has no status column itself; constraint says
    # only orders with status in {shipped, delivered, returned} have shipment rows.
    status_set = {"shipped", "delivered", "returned"}
    shipped_orders = set(shipments["order_id"].unique())
    order_status_lookup = orders.set_index("order_id")["order_status"].to_dict()
    bad_ship = sum(1 for oid in shipped_orders
                   if order_status_lookup.get(oid) not in status_set)
    cons.append({"check": "shipments only for shipped/delivered/returned",
                 "violations": int(bad_ship),
                 "rows": len(shipped_orders),
                 "ok": bool(bad_ship == 0)})

    # promo discount formula spot check on items with single promo
    items_p = order_items.dropna(subset=["promo_id"]).copy()
    items_p = items_p[items_p["promo_id_2"].isna()]
    promo_lookup = promotions.set_index("promo_id")[["promo_type", "discount_value"]]
    items_p = items_p.join(promo_lookup, on="promo_id")
    items_p = items_p.dropna(subset=["promo_type"])
    items_p["expected_discount"] = np.where(
        items_p["promo_type"] == "percentage",
        items_p["quantity"] * items_p["unit_price"] * (items_p["discount_value"] / 100.0),
        items_p["quantity"] * items_p["discount_value"],
    )
    items_p["abs_err"] = (items_p["discount_amount"] - items_p["expected_discount"]).abs()
    tol = 0.02 * items_p["expected_discount"].abs() + 0.01
    bad_promo = int((items_p["abs_err"] > tol).sum())
    cons.append({"check": "promo discount formula (single-promo items)",
                 "violations": bad_promo, "rows": len(items_p),
                 "ok": bool(bad_promo / max(len(items_p), 1) < 0.01)})

    cons_df = pd.DataFrame(cons)
    cons_df.to_csv(OUT / "constraint_checks.csv", index=False)
    print("\n=== Constraints ===")
    print(cons_df.to_string(index=False))

    # --- Cardinality checks
    card_rows = []
    # orders <-> payments 1:1
    op = orders[["order_id"]].merge(payments.groupby("order_id").size().rename("n"),
                                    left_on="order_id", right_index=True, how="left")
    op["n"] = op["n"].fillna(0).astype(int)
    card_rows.append({"relation": "orders<->payments",
                      "expected": "1:1",
                      "with_0": int((op["n"] == 0).sum()),
                      "with_1": int((op["n"] == 1).sum()),
                      "with_many": int((op["n"] > 1).sum())})
    # orders <-> shipments 1:0|1
    os_ = orders[["order_id"]].merge(shipments.groupby("order_id").size().rename("n"),
                                     left_on="order_id", right_index=True, how="left")
    os_["n"] = os_["n"].fillna(0).astype(int)
    card_rows.append({"relation": "orders<->shipments",
                      "expected": "1:0|1 (shipped/delivered/returned)",
                      "with_0": int((os_["n"] == 0).sum()),
                      "with_1": int((os_["n"] == 1).sum()),
                      "with_many": int((os_["n"] > 1).sum())})
    # orders <-> returns 1:0|many (returned status only)
    ore = orders[["order_id"]].merge(returns.groupby("order_id").size().rename("n"),
                                     left_on="order_id", right_index=True, how="left")
    ore["n"] = ore["n"].fillna(0).astype(int)
    card_rows.append({"relation": "orders<->returns",
                      "expected": "1:0|many (returned status only)",
                      "with_0": int((ore["n"] == 0).sum()),
                      "with_1": int((ore["n"] == 1).sum()),
                      "with_many": int((ore["n"] > 1).sum())})
    # orders <-> reviews 1:0|many
    orv = orders[["order_id"]].merge(reviews.groupby("order_id").size().rename("n"),
                                     left_on="order_id", right_index=True, how="left")
    orv["n"] = orv["n"].fillna(0).astype(int)
    card_rows.append({"relation": "orders<->reviews",
                      "expected": "1:0|many",
                      "with_0": int((orv["n"] == 0).sum()),
                      "with_1": int((orv["n"] == 1).sum()),
                      "with_many": int((orv["n"] > 1).sum())})
    card_df = pd.DataFrame(card_rows)
    card_df.to_csv(OUT / "cardinality_check.csv", index=False)
    print("\n=== Cardinality ===")
    print(card_df.to_string(index=False))

    # --- Order status distribution (relevant context for shipments/returns/reviews)
    status_dist = orders["order_status"].value_counts(dropna=False).reset_index()
    status_dist.columns = ["order_status", "count"]
    status_dist.to_csv(OUT / "order_status_distribution.csv", index=False)
    print("\n=== Order status ===")
    print(status_dist.to_string(index=False))

    # --- Sales reconciliation: aggregate order_items to daily Revenue/COGS, compare to sales
    print("\nReconciling order_items -> sales ...")
    oi = order_items.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
    oi = oi.merge(products[["product_id", "cogs"]].rename(columns={"cogs": "unit_cogs"}),
                  on="product_id", how="left")
    oi["line_revenue"] = oi["quantity"] * oi["unit_price"] - oi["discount_amount"].fillna(0)
    oi["line_cogs"] = oi["quantity"] * oi["unit_cogs"]
    oi["order_date"] = pd.to_datetime(oi["order_date"])
    daily = oi.groupby("order_date").agg(rev=("line_revenue", "sum"),
                                         cogs=("line_cogs", "sum")).reset_index()
    daily.columns = ["Date", "Revenue_calc", "COGS_calc"]
    sales_dt = sales.copy()
    sales_dt["Date"] = pd.to_datetime(sales_dt["Date"])
    rec = sales_dt.merge(daily, on="Date", how="outer")
    rec["rev_diff"] = rec["Revenue"] - rec["Revenue_calc"]
    rec["cogs_diff"] = rec["COGS"] - rec["COGS_calc"]
    rec["rev_pct_err"] = 100 * rec["rev_diff"].abs() / rec["Revenue"].abs()
    rec["cogs_pct_err"] = 100 * rec["cogs_diff"].abs() / rec["COGS"].abs()
    rec.to_csv(OUT / "sales_reconcile.csv", index=False)
    print(f"sales rows: {len(sales_dt)}, calc rows: {len(daily)}")
    print(f"merged rows: {len(rec)}")
    print("Reconcile stats (Revenue):")
    print(rec[["Revenue", "Revenue_calc", "rev_diff", "rev_pct_err"]].describe().to_string())
    print("Reconcile stats (COGS):")
    print(rec[["COGS", "COGS_calc", "cogs_diff", "cogs_pct_err"]].describe().to_string())

    # --- Test-window classification per table
    classify = []
    for _, r in dr.iterrows():
        if pd.isna(r["max_date"]):
            cls = "unknown"
        elif r["max_date"] >= TEST_START:
            cls = "spans-test"
        else:
            cls = "train-only"
        classify.append({"table": r["table"], "column": r["column"],
                         "min_date": r["min_date"], "max_date": r["max_date"],
                         "classification": cls})
    cl_df = pd.DataFrame(classify)
    cl_df.to_csv(OUT / "test_window_classification.csv", index=False)
    print("\n=== Test-window classification ===")
    print(cl_df.to_string(index=False))


if __name__ == "__main__":
    main()
