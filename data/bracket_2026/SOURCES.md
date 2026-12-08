# 2026-27 CFP bracket: sources and verification

Bracket announced Sunday, December 6, 2026. Entered by hand on 2026-12-07.

Cross-checked (all agree on seeds, first-round host sites, quarterfinal bowls and semifinal paths):
- Wikipedia, "2026–27 College Football Playoff" (edited 2026-12-07): https://en.wikipedia.org/wiki/2026%E2%80%9327_College_Football_Playoff
- NBC Sports full bracket: https://www.nbcsports.com/college-football/news/2026-27-college-football-playoff-full-bracket-and-scores-schedule-matchups-how-to-watch
- CBS Sports schedule: https://www.cbssports.com/college-football/news/college-football-playoff-bracket-scores-2026-27/
- Yahoo Sports: https://sports.yahoo.com/college-football/articles/2026-27-college-football-playoff-215916148.html

NOT machine-verified: the official page at collegefootballplayoff.com renders with
JavaScript and could not be read automatically. Before relying on the output,
compare `seeds.csv` and `games.csv` with the official bracket by eye.

Known inconsistency in secondary sources: kickoff time/network for Boise State at
Texas (3:30 p.m. ET on TNT per Wikipedia/CBS; one NBC regional page says 8 p.m. ESPN).
Kickoff time does not affect the model.

Conventions in games.csv:
- `slot_a` is the home team in first-round games (higher seed hosts on campus).
- Quarterfinals, semifinals and the final are neutral sites (`neutral_site=True`).
- Team names use CFBD spelling (e.g. "Miami" = Miami (FL)).
- Stadium/campus coordinates are approximate (used only for travel distance).
- Semifinal paths: Orange = Rose winner vs Peach winner (seeds 4/5/12 vs 1/8/9);
  Sugar = Cotton winner vs Fiesta winner (seeds 3/6/11 vs 2/7/10).
