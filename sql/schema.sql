-- SupplyMind AI: Database schema for MySQL 8.0+
-- Contains synthetic sample inventory data structure only (no credentials).

CREATE DATABASE IF NOT EXISTS supplymind_ai
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE supplymind_ai;

CREATE TABLE IF NOT EXISTS products (
    product_id     VARCHAR(20)    PRIMARY KEY,
    product_name   VARCHAR(150)   NOT NULL UNIQUE,
    category       VARCHAR(80)    NOT NULL,
    stock_quantity INT            NOT NULL CHECK (stock_quantity >= 0),
    reorder_level  INT            NOT NULL CHECK (reorder_level > 0),
    unit_price     DECIMAL(10, 2) NOT NULL CHECK (unit_price >= 0),
    supplier       VARCHAR(120)   NOT NULL,
    daily_sales    DECIMAL(10, 2) NOT NULL CHECK (daily_sales >= 0),
    lead_time_days INT            NOT NULL CHECK (lead_time_days > 0),
    created_at     TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
    updated_at     TIMESTAMP      DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_category (category),
    INDEX idx_supplier (supplier),
    INDEX idx_stock_qty (stock_quantity)
);
