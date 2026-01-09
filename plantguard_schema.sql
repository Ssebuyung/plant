-- PlantGuard (CoffeeGuard) database schema

-- 1) Create database (idempotent)
CREATE DATABASE IF NOT EXISTS plantguard
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_general_ci;

-- 2) Select database
USE plantguard;

-- 3) Users table
CREATE TABLE IF NOT EXISTS users (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(100) UNIQUE NOT NULL,
  password VARCHAR(255) NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 4) Predictions table
CREATE TABLE IF NOT EXISTS predictions (
  id INT AUTO_INCREMENT PRIMARY KEY,
  image_path VARCHAR(255) NOT NULL,
  predicted_class VARCHAR(100) NOT NULL,
  confidence FLOAT NOT NULL,
  severity VARCHAR(50),
  soil VARCHAR(100),
  weather VARCHAR(100),
  solution TEXT,
  tips TEXT,
  predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 5) (Optional) App user; uncomment if you want a non-root user
-- CREATE USER IF NOT EXISTS 'pguser'@'localhost' IDENTIFIED BY 'StrongPass123!';
-- GRANT ALL PRIVILEGES ON plantguard.* TO 'pguser'@'localhost';
-- FLUSH PRIVILEGES;
