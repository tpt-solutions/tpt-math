# tpt-math-money

Exact base-10 decimal and currency-tagged money arithmetic for the `tpt-math`
substrate. Amounts are stored as an `i128` mantissa and a decimal scale, so
`0.10 + 0.20` is exactly `0.30`. There are no floats, no silent overflow, and
no implicit rounding: every operation either returns the exact result or an
error that says why it could not.

The crate is `#![no_std]` with `alloc`, forbids `unsafe` code, and has no
dependencies.

## Contents

| Type | Purpose |
|---|---|
| `Decimal` | Base-10 fixed-point number: `mantissa * 10^(-scale)`, with exact `+`, `-`, `*`, rounded `/`, rounding, comparison and formatting. |
| `Currency` | A three-letter ISO 4217-style code such as `NZD`, validated on construction. |
| `Money` | A `Decimal` tagged with a `Currency`. Addition and subtraction refuse to mix currencies; `allocate` splits an amount without losing a unit. |
| `Rounding` | The explicit rounding mode used whenever a result has more digits than the target scale. |
| `MoneyError` | Every failure mode: overflow, division by zero, bad input, currency mismatch, precision loss, and so on. |
| `MAX_SCALE` | The largest supported scale (18 digits after the decimal point). |

## Design rules

- **Exact or an error.** Addition, subtraction and multiplication are exact.
  If the result does not fit in the `i128` mantissa, the call returns
  `MoneyError::Overflow`. It never wraps.
- **Rounding is explicit.** Only `checked_div`, `round`, `to_fixed` and
  `Money::round` discard digits, and each takes a `Rounding` argument. Nothing
  rounds a value behind your back.
- **Normal form.** Trailing zeros in the fraction are dropped on construction,
  so `1.50` and `1.5` are the same value: they compare equal, hash equal and
  display as `1.5`. Use `to_fixed(2, ..)` when you need a fixed number of
  places, such as `3.00` for cents.
- **Currencies do not mix.** `Money::checked_add` and `checked_sub` return
  `MoneyError::CurrencyMismatch` for different currencies. There is no FX
  conversion; that needs a rate source and a rounding policy that belong to the
  caller.

## Rounding modes

| Mode | `2.5` | `3.5` | `-2.5` | `2.49` | Use for |
|---|---|---|---|---|---|
| `HalfEven` | `2` | `4` | `-2` | `2` | Default for statements and invoices (banker's rounding). Ties do not drift upward over many operations. |
| `HalfUp` | `3` | `4` | `-3` | `2` | Tax tables or rules that say "round half up". Ties go away from zero. |
| `Truncate` | `2` | `3` | `-2` | `2` | Dropping extra digits toward zero, such as a fee that must never be overcharged. |

## Example

```rust
use tpt_math_money::{Currency, Decimal, Money, Rounding};

fn main() -> Result<(), tpt_math_money::MoneyError> {
    let nzd = Currency::new("NZD")?;
    let price = Money::new(Decimal::parse("19.99")?, nzd);

    // 19.99 * 0.15 = 2.9985, rounded to cents.
    let gst = price
        .checked_mul(&Decimal::parse("0.15")?)?
        .round(2, Rounding::HalfEven)?;
    let total = price.checked_add(&gst)?;

    assert_eq!(gst.to_string(), "3 NZD");
    assert_eq!(total.to_string(), "22.99 NZD");
    assert_eq!(total.amount().to_fixed(2, Rounding::HalfEven)?, "22.99");
    Ok(())
}
```

### Splitting a bill

`allocate` divides an amount in proportion to integer weights, in units of
`10^-scale`. The parts always sum to the original total. The remainder units go
to the earliest parts, one each:

```rust
use tpt_math_money::{Currency, Decimal, Money};

let nzd = Currency::new("NZD").unwrap();
let bill = Money::new(Decimal::parse("10.00").unwrap(), nzd);

let shares = bill.allocate(2, &[1, 1, 1]).unwrap();
let text: Vec<String> = shares.iter().map(|m| m.amount().to_string()).collect();
assert_eq!(text, ["3.34", "3.33", "3.33"]);
```

Weights may be zero (that party gets nothing), and negative amounts split the
same way as positive ones. Weights that are empty or sum to zero return
`MoneyError::InvalidWeights`. An amount with more digits than `scale` returns
`MoneyError::PrecisionLoss`, so a split never silently drops digits.

### Division needs a scale and a rounding mode

```rust
use tpt_math_money::{Decimal, Rounding};

let ten = Decimal::parse("10").unwrap();
let three = Decimal::parse("3").unwrap();
assert_eq!(
    ten.checked_div(&three, 2, Rounding::HalfEven).unwrap().to_string(),
    "3.33"
);
```

## Limits

| Quantity | Limit |
|---|---|
| Mantissa | `i128`, about 38 decimal digits in total. |
| Scale | At most `MAX_SCALE` = 18 digits after the decimal point. Parsing a longer fraction returns `MoneyError::ScaleTooLarge`. |
| Currency code | Exactly three ASCII uppercase letters. There is no registry of currencies and no minor-unit table: the caller decides how many places a currency uses. |

## Not in scope

- Floating-point conversion. There is no `From<f64>` by design, because a
  float cannot represent most decimal prices exactly.
- Exchange rates, currency conversion, or interest and amortisation schedules.
- Locale-aware formatting (thousands separators, currency symbols).
- Serialisation. Use `Display` and `Decimal::parse` to round-trip a value.

## Features

None. The crate has no Cargo features and no dependencies, so it builds the same
with and without `std`.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack. It is standalone:
it does not depend on other `tpt-math` crates, so it can be used on its own.

Licensed under MIT OR Apache-2.0.
