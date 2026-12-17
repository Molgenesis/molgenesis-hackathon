# Literature grounding through Valency MCP Bond

`scripts/valency_literature.py` calls Valency's MCP Bond server to (1) build the reading list behind each evaluation
choice in `docs/confidence.md` and (2) tabulate how much literature ties each library family to meteorites and to
HR-AFM imaging, which is evidence for the "is the unknown in our library" prior that the final confidence depends on.

**Status: the client passes its test against a local stand-in server. It has NOT yet been run against Valency**, because
that needs a personal access token. No Valency results are in this folder until someone runs it.

To run (2 minutes):
1. Sign up at https://app.valency.io/hub-signup (free for academics and non-profits, per the hackathon resources page).
2. In Valency Hub open **Access tokens**, create a token, and put it in your shell: `export VALENCY_TOKEN=...`
   (or in a `.env` file, which is git-ignored). Never commit or paste the token anywhere.
3. `python scripts/valency_literature.py describe` should print the source list. Then:
   `python scripts/valency_literature.py evaluation` and
   `python scripts/valency_literature.py families ResolveFusion/catalog.json`
4. Commit the two `.md` and two `.json` files it writes here.

Terms to respect (https://www.valency.io/terms/): free use is for "personal research, internal evaluation, and
non-commercial experimentation"; do not store "any significant portion of the Content" or build a wrapper that exposes
the API to others. The script therefore keeps titles, identifiers and links only, and each user runs it with their own token.

A hit is a lead to read, not a verified citation: check that a paper supports the sentence before citing it.
