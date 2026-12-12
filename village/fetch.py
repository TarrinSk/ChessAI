"""Download every Chess.com game for a player into data/games.json."""
import json, os, sys, time, urllib.request

USER = (sys.argv[1] if len(sys.argv) > 1 else "MrTazz16").lower()
UA = {"User-Agent": f"ChessAI village (github.com/TarrinSk/ChessAI; player {USER})"}


def get(url):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=30).read()
        except Exception as err:  # rate limits / transient errors
            last = err
            time.sleep(2 + attempt * 3)
    raise last


archives = json.loads(get(f"https://api.chess.com/pub/player/{USER}/games/archives"))["archives"]
games = []
for url in archives:
    games += json.loads(get(url)).get("games", [])
    time.sleep(0.3)
os.makedirs("data", exist_ok=True)
json.dump(games, open("data/games.json", "w"))
print(f"{len(archives)} months, {len(games)} games")
