# Sample Induced Markdown Skill Cards — EU Legal Legislation (EuroVoc Taxonomy)

### [S0139] Fruit and Vegetable Entry Price Regulations
- **Trigger Cues**: Commission regulations establishing standard import values or entry prices for fresh fruit and vegetables, referencing market organisation rules and price-fixing mechanisms.
- **Indications**: Text mentions establishing standard import values or entry prices for fruit and vegetables; References to Commission Regulations on import arrangements for fruit and vegetables; Context of common organisation of agricultural markets and price determination; Presence of terms like minimum price, representative prices, or price fixing for plant products
- **Differential Boundaries**: Pick this skill when the document focuses on price-setting for fruit and vegetables under agricultural market rules, not general trade policy or export procedures; Avoid when the text concerns milk products, preserved goods, or export opening measures, which indicate different regulatory domains; Distinguish from broader trade policy clusters by the specific coupling of plant product pricing with agricultural policy instruments
- **Domain Principle**: This skill captures regulations that set entry prices for fruit and vegetables within the EU's agricultural market framework, where price determination is the central regulatory action.
- **High-Confidence Core (>=70%, prioritize top slots)**: `agricultural policy` (100%), `plant product` (99%), `prices` (95%)
- **Rule**: When Document establishes standard import values for fruit and vegetables -> ADD [prices, agricultural policy, plant product] (Core regulatory pattern for entry price determination in agricultural markets)
- **Rule**: When Text mentions milk, milk products, or preserved goods -> AVOID [plant product, prices] (These indicate dairy or processed product regulations, not fresh fruit and vegetable pricing)
- **Rule**: When Document concerns export opening or commission whereas clauses without price-setting -> AVOID [agricultural policy] (Export procedures or general recitals do not indicate entry price regulation)
- **Common Pitfalls to Avoid**: `trade` (General trade policy documents may mention imports but lack specific fruit and vegetable price-fixing mechanisms); `trade policy` (Broad trade policy frameworks do not center on standard import values for plant products)

---

### [S0419] Plant Product Price Fixing and Market Intervention
- **Trigger Cues**: Documents establishing or amending minimum selling prices, entry prices, or disposal procedures for fruit, vegetables, cereals, or other plant-based commodities, often citing Commission Regulations and common market organization rules.
- **Indications**: Text explicitly sets a minimum price or standard import value for fruit, vegetables, or cereals.; Mentions withdrawal from market or disposal to processing industries for plant products.; References common organization of the market for a specific plant commodity.; Uses terms like 'fixing minimum price', 'selling prices', 'entry price', 'fruit and vegetables'.
- **Differential Boundaries**: If the text covers broader agricultural policy or trade policy without specific price-fixing for plant products, prefer rivals S0139 or S0231.; If the text focuses on price mechanisms for animal products (e.g., milk, olive oil) or maximum prices, this skill is not appropriate.; When the document's primary focus is export arrangements or technical regulations rather than domestic plant product pricing, avoid this skill.
- **Domain Principle**: The skill applies when the legal text directly regulates prices or market intervention for plant-based agricultural commodities, as evidenced by explicit price-fixing language and references to fruit, vegetables, or cereals.
- **High-Confidence Core (>=70%, prioritize top slots)**: `plant product` (100%), `prices` (100%)
- **Rule**: When Text includes 'fixing minimum price' or 'minimum selling price' for fruit or vegetables. -> ADD [plant product, prices] (Core cue for plant product price intervention.)
- **Rule**: When Text mentions 'entry price' or 'standard import values' for fruit and vegetables. -> ADD [plant product, prices] (Directly ties to import price determination for plant products.)
- **Rule**: When Text specifies 'fixing maximum' price or involves milk, milk products, or olive oil. -> AVOID [plant product, prices] (Exclusion cues indicate animal products or maximum price regimes not covered.)
- **Rule**: When Text primarily concerns export refunds or trade policy without plant product price fixing. -> AVOID [plant product, prices] (Export focus is an exclusion cue; rival skills may apply.)
- **Common Pitfalls to Avoid**: `agricultural policy` (Do not apply when the text broadly addresses agricultural policy without specific plant product price-fixing details.); `trade policy` (Avoid if the document is mainly about trade policy or export arrangements rather than domestic price intervention for plant products.)

---

### [S0210] EU Trade Policy for Processed Agri Exports
- **Trigger Cues**: Commission regulations concerning export refunds, advance fixing, and standing tenders for processed agricultural goods, especially dairy products, milk powder, butter, and olive oil, referencing common market organizations.
- **Indications**: Text mentions export refunds, advance fixing, or standing invitation to tender for agricultural exports.; Documents concern dairy products, milk powder, butter, or olive oil under a common market organization.; Legal basis cites Council Regulations establishing common organizations of the market for milk, milk products, or oils and fats.; Commission regulation format addressing export refund rates or tender procedures for processed agricultural goods.
- **Differential Boundaries**: Choose this skill when the text centers on export refunds or tender procedures for processed agricultural goods, not general price or economic policy discussions.; Avoid when the text primarily addresses broad agricultural policy, cooperation policy, or price-setting mechanisms without a specific export refund or processed-product trade focus.; Distinguish from general trade policy clusters by the presence of specific processed agricultural product references such as milk, butter, or olive oil.
- **Domain Principle**: The skill captures EU regulations that combine trade policy instruments (export refunds, tenders) with processed agricultural product market organizations, particularly dairy and olive oil sectors.
- **High-Confidence Core (>=70%, prioritize top slots)**: `trade policy` (100%), `processed agricultural produce` (99%)
- **Rule**: When Text references milk, milk products, butter, or milk powder in an export refund or tender context -> ADD [processed agricultural produce] (Dairy products are processed agricultural goods subject to specific market organization and export refund rules.)
- **Rule**: When Text references olive oil or oils and fats under a common market organization -> ADD [processed agricultural produce] (Olive oil is a processed agricultural product governed by common market organization regulations.)
- **Rule**: When Text concerns export refunds, advance fixing, or standing invitation to tender for agricultural exports -> ADD [trade policy] (Export refund and tender mechanisms are core trade policy instruments.)
- **Rule**: When Text mentions fruit, cereals, vegetables, tariff quotas, or seeds without processed dairy or oil product context -> AVOID [processed agricultural produce] (These cues indicate unprocessed agricultural products or different trade measures, not processed agricultural produce.)
- **Common Pitfalls to Avoid**: `prices` (Do not apply when the text is primarily about price setting or price monitoring rather than export refunds or processed product trade measures.); `agricultural policy` (Avoid when the text addresses broad agricultural policy or cooperation without a specific trade instrument for processed agricultural products.); `economic policy` (Do not use for general economic policy discussions that lack export refund, tender, or processed agricultural product specifics.)

---
