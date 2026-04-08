-- ============================================================================
-- create_tables.sql
-- Government Procurement Intelligence — Star Schema DDL
-- ============================================================================

-- Drop existing tables (in correct dependency order)
DROP TABLE IF EXISTS fact_contracts CASCADE;
DROP TABLE IF EXISTS dim_vendors   CASCADE;
DROP TABLE IF EXISTS dim_buyers    CASCADE;
DROP TABLE IF EXISTS dim_countries  CASCADE;
DROP TABLE IF EXISTS dim_sectors   CASCADE;
DROP TABLE IF EXISTS dim_date      CASCADE;

-- ── Dimension: Vendors ───────────────────────────────────────────────────────
CREATE TABLE dim_vendors (
    vendor_id              SERIAL PRIMARY KEY,
    vendor_name            VARCHAR(500),
    vendor_name_normalized VARCHAR(500),
    vendor_country         VARCHAR(200),
    vendor_iso3            VARCHAR(3)
);

CREATE INDEX idx_vendors_normalized ON dim_vendors (vendor_name_normalized);
CREATE INDEX idx_vendors_iso3       ON dim_vendors (vendor_iso3);

-- ── Dimension: Buyers ────────────────────────────────────────────────────────
CREATE TABLE dim_buyers (
    buyer_id      SERIAL PRIMARY KEY,
    buyer_name    VARCHAR(500),
    buyer_country VARCHAR(200),
    buyer_type    VARCHAR(100)
);

CREATE INDEX idx_buyers_country ON dim_buyers (buyer_country);

-- ── Dimension: Countries ─────────────────────────────────────────────────────
CREATE TABLE dim_countries (
    country_id   SERIAL PRIMARY KEY,
    country_name VARCHAR(200),
    iso3         VARCHAR(3) UNIQUE,
    region       VARCHAR(200),
    income_group VARCHAR(100),
    cpi_score    FLOAT,
    gdp_usd      FLOAT
);

CREATE INDEX idx_countries_iso3 ON dim_countries (iso3);

-- ── Dimension: Sectors ───────────────────────────────────────────────────────
CREATE TABLE dim_sectors (
    sector_id     SERIAL PRIMARY KEY,
    sector_name   VARCHAR(500),
    sector_code   VARCHAR(10),
    parent_sector VARCHAR(500)
);

-- ── Dimension: Date ──────────────────────────────────────────────────────────
CREATE TABLE dim_date (
    date_id           SERIAL PRIMARY KEY,
    full_date         DATE,
    year              INT,
    quarter           INT,
    month             INT,
    month_name        VARCHAR(20),
    day_of_week       VARCHAR(20),
    is_fiscal_year_end BOOLEAN DEFAULT FALSE
);

CREATE INDEX idx_date_full  ON dim_date (full_date);
CREATE INDEX idx_date_year  ON dim_date (year);

-- ── Fact: Contracts ──────────────────────────────────────────────────────────
CREATE TABLE fact_contracts (
    contract_id               VARCHAR(200) PRIMARY KEY,
    vendor_id                 INT REFERENCES dim_vendors (vendor_id),
    buyer_id                  INT REFERENCES dim_buyers (buyer_id),
    country_id                INT REFERENCES dim_countries (country_id),
    sector_id                 INT REFERENCES dim_sectors (sector_id),
    date_id                   INT REFERENCES dim_date (date_id),
    contract_amount           FLOAT,
    contract_amount_usd       FLOAT,
    num_tenderers             INT,
    award_to_publish_gap_days INT,
    procurement_method        VARCHAR(200),
    is_single_bid             BOOLEAN DEFAULT FALSE,
    is_fast_award             BOOLEAN DEFAULT FALSE,
    is_price_outlier          BOOLEAN DEFAULT FALSE,
    is_repeat_vendor          BOOLEAN DEFAULT FALSE,
    source                    VARCHAR(50)
);

CREATE INDEX idx_fact_vendor    ON fact_contracts (vendor_id);
CREATE INDEX idx_fact_buyer     ON fact_contracts (buyer_id);
CREATE INDEX idx_fact_country   ON fact_contracts (country_id);
CREATE INDEX idx_fact_sector    ON fact_contracts (sector_id);
CREATE INDEX idx_fact_date      ON fact_contracts (date_id);
CREATE INDEX idx_fact_source    ON fact_contracts (source);
CREATE INDEX idx_fact_outlier   ON fact_contracts (is_price_outlier);
CREATE INDEX idx_fact_single    ON fact_contracts (is_single_bid);
