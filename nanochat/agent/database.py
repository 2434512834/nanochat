"""One immutable in-memory SQLite snapshot per query, inside the Linux sandbox."""
from .sandbox import execute

SQL = """
import json, re, sqlite3, sys
tables, query = json.load(sys.stdin)
db = sqlite3.connect(":memory:")
def ident(key):
    if not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", key):
        raise ValueError("Invalid identifier")
    return '"' + key + '"'
for name, rows in tables.items():
    columns = list(rows[0])
    table = ident(name)
    db.execute("CREATE TABLE " + table + " (" + ",".join(map(ident,columns)) + ")")
    db.executemany("INSERT INTO " + table + " VALUES (" + ",".join("?" for _ in columns) + ")",
                   ([row[k] for k in columns] for row in rows))
db.execute("PRAGMA query_only=ON")
safe = {"sum","avg","min","max","count","round","length","lower","upper","abs","coalesce","like"}
def authorize(op, a, b, schema, origin):
    if (op == sqlite3.SQLITE_SELECT or (op == sqlite3.SQLITE_READ and a in tables)
            or (op == sqlite3.SQLITE_FUNCTION and b in safe)):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY
db.set_authorizer(authorize)
db.set_progress_handler(lambda: 1, 250000)
cursor = db.execute(query)
rows = cursor.fetchmany(51)
out = json.dumps(dict(columns=[c[0] for c in cursor.description], rows=rows[:50],
                      truncated=len(rows)>50), allow_nan=False)
if len(out)>16384:
    raise ValueError("Narrow your query")
print(out)
"""


def query(tables, sql):
    if not isinstance(sql, str) or not 0 < len(sql) <= 2048:
        raise ValueError("Expected a short SELECT query")
    return execute(SQL, [tables, sql])
