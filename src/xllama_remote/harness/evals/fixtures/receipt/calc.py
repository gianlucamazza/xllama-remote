"""Tiny calculator for shopping receipts: prices, discounts and VAT."""


def parse_price(text):
    """'12,50 €' or '12.50' -> 12.5"""
    cleaned = text.replace("€", "").replace(",", ".").strip()
    return float(cleaned)


def parse_percent(text):
    """'15%' -> 0.15"""
    return float(text.strip().rstrip("%"))


def apply_discount(price, discount):
    """Price after a discount written as a percentage, e.g. '20%'."""
    return round(price * (1 - parse_percent(discount)), 2)


def add_vat(price, rate="22%"):
    """Price with VAT added (Italian standard rate by default)."""
    return round(price * (1 + parse_percent(rate)), 2)
