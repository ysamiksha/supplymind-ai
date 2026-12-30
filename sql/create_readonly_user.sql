-- SupplyMind AI: Create a restricted READ-ONLY MySQL user for the application.
--
-- IMPORTANT:
--   1. Run this in MySQL Workbench or the mysql CLI as root.
--   2. Replace 'REPLACE_WITH_STRONG_LOCAL_PASSWORD' with your own strong password.
--   3. Put that SAME password ONLY in your local ignored .env file (MYSQL_PASSWORD).
--   4. NEVER commit real passwords to GitHub.

CREATE USER IF NOT EXISTS 'supplymind_reader'@'localhost'
IDENTIFIED BY 'REPLACE_WITH_STRONG_LOCAL_PASSWORD';

-- Grant SELECT (read-only) access ONLY on supplymind_ai.products.
-- No INSERT, UPDATE, DELETE, DROP, or ALTER privileges are granted.
GRANT SELECT ON supplymind_ai.products TO 'supplymind_reader'@'localhost';

FLUSH PRIVILEGES;

-- Optional verification (run while logged in as root):
SHOW GRANTS FOR 'supplymind_reader'@'localhost';
