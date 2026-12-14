"""Live form watch: look at the player's latest Chess.com games and ping a phone when a red flag goes up.

Red flags (from the Form Barometer): three straight losses in a session, the game right after losing on time
(for ten minutes), and playing rated games in the 17:00-21:00 or 23:00-03:00 windows (SAST).
Pings go to an ntfy.sh topic; each flag pings once per session. State lives in .watch/state.json."""
import json, os, sys, time, urllib.request, urllib.error

USER = os.environ.get("PLAYER", "mrtazz16").lower(); TOPIC = os.environ["NTFY_TOPIC"]
UA = {"User-Agent": "ChessAI form watch (github.com/TarrinSk/ChessAI)"}
SAST = 2 * 3600; GAP = 40 * 60; ACTIVE = 20 * 60


def get(url):
    try: return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
    except urllib.error.HTTPError: return {}


now = time.time(); t = time.gmtime(now); prev = time.gmtime(now - 3 * 86400)
games = []
for y, m in sorted({(t.tm_year, t.tm_mon), (prev.tm_year, prev.tm_mon)}):
    games += get(f"https://api.chess.com/pub/player/{USER}/games/{y}/{m:02d}").get("games", [])
games = sorted((g for g in games if g.get("rated") and g.get("time_class") in ("bullet", "blitz", "rapid")), key=lambda g: g["end_time"])
if "--last" in sys.argv and games: print(games[-1]["pgn"]); print(games[-1]["url"])
if not games or now - games[-1]["end_time"] > ACTIVE:
    print("not playing right now"); sys.exit(0)
session = [games[-1]]
for g in reversed(games[:-1]):
    if session[0]["end_time"] - g["end_time"] > GAP: break
    session.insert(0, g)
def mine(g): return g["white"] if g["white"]["username"].lower() == USER else g["black"]
res = [mine(g)["result"] for g in session]
streak = 0
for r in reversed(res):
    if r in ("win",) or r in ("agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"): break
    streak += 1
last = session[-1]; lost_on_time = mine(last)["result"] == "timeout"
hour = time.gmtime(now + SAST).tm_hour
flags = []
if streak >= 3: flags.append(("streak", "Three straight losses", f"That's {streak} in a row. Your data says you play about 47 Elo under your rating from here. Call the rated session: 960, puzzles or the Danger Room."))
if lost_on_time and now - last["end_time"] < 600: flags.append(("time", "Lost on time", "Take ten minutes before the next rated game. Straight back in costs you about 25 Elo; after a ten-minute break the effect disappears."))
if 17 <= hour < 21: flags.append(("evening", "Evening window", "17:00 to 21:00 is a red-flag window: you play about 21 Elo under your rating. Unrated or 960?"))
if hour >= 23 or hour < 3: flags.append(("late", "Late-night window", "11pm to 3am is a red-flag window: about 16 Elo under your rating. Your best chess is in the morning."))
os.makedirs(".watch", exist_ok=True)
try: state = json.load(open(".watch/state.json"))
except Exception: state = {}
sid = session[0]["url"]; sent = []
for key, title, msg in flags:
    k = f"{sid}|{key}" if key in ("evening", "late") else f"{last['url']}|{key}"
    if k in state: continue
    req = urllib.request.Request(f"https://ntfy.sh/{TOPIC}", data=msg.encode(), headers={"Title": title, "Tags": "chess_pawn,warning", "Priority": "high" if key in ("streak", "time") else "default"})
    urllib.request.urlopen(req, timeout=30); state[k] = int(now); sent.append(title)
state = {k: v for k, v in state.items() if now - v < 3 * 86400}
json.dump(state, open(".watch/state.json", "w"), indent=0)
print("session games", len(session), "results", res, "streak", streak, "hour", hour, "sent", sent)
