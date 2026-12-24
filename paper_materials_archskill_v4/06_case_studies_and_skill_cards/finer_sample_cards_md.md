# Sample Induced Markdown Skill Cards — US-GAAP Financial Accounting (FiNER-139 XBRL)

### [S0131] DebtInstrumentInterestRateStatedPercentage Archetype
- **Trigger Cues**: Triggered by cues: notes, notes_due, SPAN_NUM_FLOAT, senior_notes, tag_4.875.
- **Indications**: Frequent cue: notes; Frequent cue: notes_due; Frequent cue: SPAN_NUM_FLOAT
- **Differential Boundaries**: Avoid when exclusion cues dominate: SPAN_NUM_INT, amount_senior, million
- **Domain Principle**: Empirically co-occurring domain labels grounded in training cluster statistics.
- **High-Confidence Core (>=70%, prioritize top slots)**: `DebtInstrumentInterestRateStatedPercentage` (100%)

---

### [S0003] Maximum Borrowing Capacity Under Credit Facilities
- **Trigger Cues**: Numeric amounts paired with revolving credit, line of credit, or borrowing arrangements where the sentence describes the total capacity, limit, or maximum amount that can be borrowed under the facility, often mentioning amendments, renewals, or capacity increases.
- **Indications**: A dollar amount appears alongside phrases describing a credit facility, line of credit, or borrowing arrangement; Text states the facility allows borrowings 'up to' an amount or has a 'borrowing capacity' or 'limit'; Sentence references a revolving credit facility, swingline, or securitization facility capacity
- **Differential Boundaries**: Use when the amount represents the total/maximum capacity of a credit facility, not the amount currently outstanding or drawn; Do not apply when the amount is described as remaining available borrowing capacity after draws, or when the facility is a term loan with a maturity date; Distinguish from share counts, restructuring costs, or other numeric line items that lack facility-capacity language
- **Domain Principle**: The tag captures the contractual maximum borrowing capacity of a credit facility, so the numeric value must be tied to the facility's stated limit rather than actual borrowings, availability, or unrelated financial amounts.
- **High-Confidence Core (>=70%, prioritize top slots)**: `LineOfCreditFacilityMaximumBorrowingCapacity` (100%)
- **Rule**: When Sentence says a credit facility or line of credit allows borrowings 'up to' a dollar amount -> ADD [LineOfCreditFacilityMaximumBorrowingCapacity] (Directly describes the maximum capacity of the facility)
- **Rule**: When Text mentions 'borrowing capacity' or 'limit' in connection with a revolving credit facility -> ADD [LineOfCreditFacilityMaximumBorrowingCapacity] (Facility capacity language maps to maximum borrowing capacity)
- **Rule**: When Amount is described as currently available borrowing under an existing facility after draws -> AVOID [LineOfCreditFacilityMaximumBorrowingCapacity] (Available remaining capacity is not the facility's maximum capacity)
- **Rule**: When Sentence ties the amount to a term loan maturity or a facility that has matured -> AVOID [LineOfCreditFacilityMaximumBorrowingCapacity] (Maturity or term-loan context indicates a different financial concept)
- **Common Pitfalls to Avoid**: `CommonStockSharesOutstanding` (Share counts are numeric but unrelated to credit facility capacity); `RestructuringAndRelatedCostExpectedCost1` (Expected restructuring costs are not borrowing capacity amounts)

---

### [S0024] Debt Instrument Face Amount Tagging
- **Trigger Cues**: Text mentions debt issuance, aggregate principal, notes, loans, or amounts with 'issued' and a dollar figure, often with 'million' or 'aggregate principal amount'.
- **Indications**: Sentence contains 'issued' followed by a monetary amount and 'aggregate principal amount'.; References to 'notes', 'loan', 'indenture', or 'term loan' with a specified principal value.; Monetary figure appears in a context of debt financing or borrowing.; Use of phrases like 'principal amount' or 'face amount' near the number.
- **Differential Boundaries**: Do not tag when the amount refers to shares outstanding (CommonStockSharesOutstanding) or restructuring expected costs.; Avoid tagging when the text discusses repayment or unsecured revolving amounts, not the face amount of a debt instrument.; Exclude cases where the number is part of a maturity or interest rate (e.g., '4.875%') rather than principal.
- **Domain Principle**: The tag captures the face value of a debt instrument, typically the principal amount issued, which is distinct from share counts or cost estimates.
- **High-Confidence Core (>=70%, prioritize top slots)**: `DebtInstrumentFaceAmount` (100%)
- **Rule**: When Sentence includes 'issued' and a dollar amount with 'aggregate principal' -> ADD [DebtInstrumentFaceAmount] (Directly indicates the face amount of a newly issued debt instrument.)
- **Rule**: When Text mentions 'repaid' or 'unsecured revolving' -> AVOID [DebtInstrumentFaceAmount] (These terms refer to repayment or revolving facilities, not the face amount of a specific debt instrument.)
- **Rule**: When Amount appears with 'shares' or 'outstanding shares' -> AVOID [DebtInstrumentFaceAmount] (Shares outstanding are not debt principal and belong to a different tag.)
- **Common Pitfalls to Avoid**: `CommonStockSharesOutstanding` (When the number represents shares of stock, not a debt principal amount.); `RestructuringAndRelatedCostExpectedCost1` (When the amount is an expected restructuring cost, not a debt instrument face value.)

---
