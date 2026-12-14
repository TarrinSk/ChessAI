"""Collect results/*.json into results/leaderboard.md."""
import glob, json, time
rows = sorted((d for d in (json.load(open(f)) for f in glob.glob("results/*.json") if not f.endswith(("leaderboard.json", "analysis.json"))) if isinstance(d, dict) and "top1" in d), key=lambda r: -r["top1"])
lines = [f"# Village leaderboard\n\nUpdated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Move-matching on the last 4 weeks of games (after ply 10).\n",
         "| Villager | Top-1 match | Expected | Weights | Passes over data |", "|---|---|---|---|---|"]
for r in rows:
    exp = "" if r.get("exp") is None else "%.1f%%" % (r["exp"] * 100)
    params = "" if r.get("params") is None else "{:,}".format(r["params"])
    lines.append("| %s | %.1f%% | %s | %s | %s |" % (r["name"], r["top1"] * 100, exp, params, r.get("epochs", "")))
open("results/leaderboard.md", "w").write("\n".join(lines) + "\n")
json.dump([{k: v for k, v in r.items() if k != "log"} for r in rows], open("results/leaderboard.json", "w"), indent=1)
print("\n".join(lines))
