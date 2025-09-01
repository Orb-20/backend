-- Generated: 2025-08-31T09:19:15.123447Z
-- NL query: what was temprature on 23 janaury 2022?

SELECT AVG(t0.temp_degc) AS avg_temperature FROM levels AS t0 INNER JOIN profiles AS t1 ON t0.profile_id = t1.profile_id WHERE t1.juld >= '2022-01-23' AND t1.juld < '2022-01-24' AND t0.temp_degc < 9000
