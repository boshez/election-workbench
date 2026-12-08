"""Source adapters. Each turns one source's file into the standard results table.

The standard table has these columns, in this order:
    year, position, region, province, city, district, is_geographic,
    candidate, last_name, party, votes
"""

STANDARD_COLUMNS = [
    "year", "position", "region", "province", "city", "district", "is_geographic",
    "candidate", "last_name", "party", "votes",
]
