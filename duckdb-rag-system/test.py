import duckdb
import pandas as pd




con = duckdb.connect("rag.duckdb")

df = con.execute("SELECT * FROM chunks").df()

print(df)

con.close()