"""
genre_taxonomy.py - which genre family every MusicBrainz genre belongs to.

Builds Data/genre_hierarchy.csv, the file the other scripts use for genre_family.

MusicBrainz records three kinds of relationship between two genres (table l_genre_genre):
    subgenre       "indie rock is a subgenre of alternative rock"
    fusion of      "pop rock is a fusion of pop and rock"
    influenced by  "post-rock is influenced by ambient"        (not used here)

How the family of a genre is found:
    1. Follow the "subgenre of" links up to the top. The genre at the top is the family
       (indie rock -> alternative rock -> rock, so the family is rock).
       A genre with more than one parent uses the first parent in alphabetical order.
    2. If the top genre is a fusion genre (it has no subgenre parent, but is a fusion of other genres),
       it takes the family of one of the genres it is a fusion of: the one whose family has the most genres.
       (pop rock is a fusion of pop and rock; the rock family is bigger, so pop rock and its subgenres go to rock.)
    3. A genre with no parent of either kind is its own family (rock, jazz, punk, ...).

Columns of the output:
    genre, parent, all_parents, n_parents, depth, n_children   the subgenre links (as before)
    family          the family after steps 1-3
    family_via      "subgenre", "fusion" or "own" (how the family was found)
    fusion_parents  the genres it is a fusion of (only for genres without a subgenre parent)

It runs by itself: add_genre_family() in listens_slice.py calls build_taxonomy() whenever genre_family = True,
so the families are always made with these rules. The result is also saved to GENRE_TAX_PATH, so it can be read,
but only when it differs from the file that is already there (so a normal run does not change a file in git).

Input: the MusicBrainz tables genre, link_type and link (in MB_PATH), and l_genre_genre
(copied unchanged from mbdump.tar.bz2 into the Data folder, because it is not in the extracted tables).
"""

from pathlib import Path

import pandas as pd


def read_table(path, columns):
    """Read a MusicBrainz table (tab-separated, no header) and keep only the given columns {position: name}."""
    table = pd.read_csv(path, sep="\t", header=None, usecols=list(columns), dtype=str,
                        quoting=3, na_values=["\\N"], keep_default_na=False)
    return table.rename(columns=columns)


def build_taxonomy(mb_path, links_path, output=None):
    mb_path = Path(mb_path)

    # --- 1. read the tables -------------------------------------------------------
    genres = read_table(mb_path / "genre", {0: "id", 2: "name"})                       # 2,221 official genres
    link_type = read_table(mb_path / "link_type", {0: "id", 4: "type0", 5: "type1", 6: "name"})
    link_type = link_type[(link_type["type0"] == "genre") & (link_type["type1"] == "genre")]
    links = read_table(links_path, {1: "link", 2: "entity0", 3: "entity1"})          # one row per relationship
    link = read_table(mb_path / "link", {0: "id", 1: "link_type"})
    link = link[link["id"].isin(links["link"])]                                         # only the genre relationships

    # --- 2. join: relationship -> its kind -> the two genre names ------------------
    name = genres.set_index("id")["name"]
    rel = (links.merge(link, left_on="link", right_on="id")
                .merge(link_type[["id", "name"]].rename(columns={"id": "link_type", "name": "kind"}), on="link_type"))
    rel["genre0"] = rel["entity0"].map(name)
    rel["genre1"] = rel["entity1"].map(name)

    # subgenre: entity0 is the parent, entity1 the subgenre
    sub = rel[rel["kind"] == "subgenre"].rename(columns={"genre0": "parent", "genre1": "child"})[["parent", "child"]]
    # fusion of: entity0 is the fusion genre, entity1 one of the genres it mixes
    fus = rel[rel["kind"] == "fusion of"].rename(columns={"genre0": "genre", "genre1": "of"})[["genre", "of"]]

    # --- 3. the subgenre hierarchy (step 1) -------------------------------------------
    parents = sub.groupby("child")["parent"].apply(lambda p: sorted(set(p)))
    table = pd.DataFrame({"genre": sorted(genres["name"])}).set_index("genre")
    table["parent"] = parents.map(lambda p: p[0])                                       # first parent alphabetically
    table["all_parents"] = parents.map(" | ".join)
    table["n_parents"] = parents.map(len).reindex(table.index).fillna(0).astype(int)
    table["n_children"] = sub.groupby("parent")["child"].nunique().reindex(table.index).fillna(0).astype(int)

    def top_and_depth(g):
        """Follow the first parent up to the top. Returns (top genre, number of steps)."""
        depth, seen = 0, {g}
        while isinstance(table.at[g, "parent"], str) and table.at[g, "parent"] not in seen:
            g = table.at[g, "parent"]; seen.add(g); depth += 1
        return g, depth

    tops = {g: top_and_depth(g) for g in table.index}
    table["depth"] = [tops[g][1] for g in table.index]
    table["family"] = [tops[g][0] for g in table.index]

    # --- 4. fusion genres at the top get a family (step 2) ------------------------
    fusion_of = fus.groupby("genre")["of"].apply(lambda o: sorted(set(o)))
    family_size = table["family"].value_counts()                                        # genres per family, from step 1

    def family_of(g, seen=()):
        """The family of genre g after step 2: a fusion genre at the top takes the family of the genre it is
        a fusion of whose family has the most genres (ties: alphabetical)."""
        top = table.at[g, "family"]
        if top not in fusion_of.index or top in seen:
            return top
        candidates = {p: family_of(p, seen + (top,)) for p in fusion_of[top]}
        best = min(candidates, key=lambda p: (-family_size.get(candidates[p], 1), p))
        return candidates[best]

    old_family = table["family"].copy()
    table["family"] = [family_of(g) for g in table.index]
    table["family_via"] = "subgenre"
    table.loc[table["depth"] == 0, "family_via"] = "own"
    table.loc[table["family"] != old_family, "family_via"] = "fusion"
    table["fusion_parents"] = fusion_of.map(" | ".join).reindex(table.index).where(table["depth"] == 0)

    # --- 5. check and save ----------------------------------------------------------
    assert table.index.is_unique and len(table) == len(genres), "every genre must appear exactly once"
    print(f"      genre taxonomy: {len(table):,} genres in {table['family'].nunique():,} families "
          f"({(table['family_via'] == 'fusion').sum():,} of them placed through a fusion link, e.g. pop rock -> {table.at['pop rock', 'family']})")

    columns = ["parent", "all_parents", "n_parents", "family", "depth", "n_children", "family_via", "fusion_parents"]
    if output is not None:
        save_if_changed(table[columns].reset_index().to_csv(index=False, lineterminator="\n"), output)
    return table


def save_if_changed(text, output):
    """Write the taxonomy file only when its content is different from the file that is already there.
    The result is the same on every run unless the MusicBrainz tables or the rules above change, so normally
    nothing is written and git does not see a changed file. Line endings are always \n, also on Windows."""
    path = Path(output)
    if path.exists() and path.read_text(encoding="utf-8").replace("\r\n", "\n") == text:
        return
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"      genre taxonomy: {path.name} updated (the MusicBrainz tables or the rules changed)")
