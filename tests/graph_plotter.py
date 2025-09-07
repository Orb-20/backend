import pandas as pd
from sqlalchemy import create_engine
import plotly.express as px
import os

# Create DB connection
dsn = os.getenv("DB_DSN", "postgresql://user:password@localhost:5432/mydb")
engine = create_engine(dsn)

# SQL query
sql = """
SELECT pres_dbar, temp_degc
FROM profiles
WHERE profile_id = 15
ORDER BY pres_dbar DESC
LIMIT 200;
"""

# Fetch into DataFrame
df = pd.read_sql(sql, engine)

# Plot
fig = px.line(df, x="temp_degc", y="pres_dbar", title="Temperature vs Depth (Profile 15)")
fig.update_yaxes(autorange="reversed")
fig.show()
import pandas as pd
from sqlalchemy import create_engine
import plotly.express as px
import os

# Create DB connection
dsn = os.getenv("DB_DSN", "postgresql://user:password@localhost:5432/mydb")
engine = create_engine(dsn)

# SQL query
sql = """
SELECT pres_dbar, temp_degc
FROM profiles
WHERE profile_id = 15
ORDER BY pres_dbar DESC
LIMIT 200;
"""

# Fetch into DataFrame
df = pd.read_sql(sql, engine)

# Plot
fig = px.line(df, x="temp_degc", y="pres_dbar", title="Temperature vs Depth (Profile 15)")
fig.update_yaxes(autorange="reversed")
fig.show()
