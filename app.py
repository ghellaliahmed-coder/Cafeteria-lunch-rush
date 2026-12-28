"""Interactive view of the model. Run: python app.py  (opens the browser)."""
import json
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import model

PAGE = Path(__file__).parent / "index.html"
PORT = 8000


@lru_cache(maxsize=None)
def summary(stations, tills, stagger, limit):
    s = model.replicate(stations, tills, schedule(stagger), limit)
    return {"worst_wait": s["worst_wait"], "lost_pct": s["lost_pct"],
            "meets": model.meets_target(s)}


def schedule(stagger):
    return model.staggered() if stagger else model.ARRIVALS


def payload(stations, tills, seed, stagger, limit):
    students = model.simulate(stations, tills, seed, schedule(stagger),
                              max_queue=limit)
    return {
        "stations": stations, "tills": tills, "seed": seed,
        "target": model.TARGET, "max_lost": model.MAX_LOST,
        "close": model.CLOSE, "arrivals": schedule(stagger), "reps": model.REPS,
        "summary": summary(stations, tills, stagger, limit),
        "students": [[round(x, 3) for x in (s.arrive, s.food_start, s.food_end,
                                            s.pay_start, s.pay_end)]
                     + [s.station, s.till, int(s.balked)] for s in students],
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif url.path == "/run":
            try:
                q = parse_qs(url.query)
                s, c, seed, stagger, limit = (
                    int(q[k][0]) for k in ("s", "c", "seed", "stagger", "limit"))
                if not (1 <= s <= 14 and 1 <= c <= 10 and 0 <= seed < 10**6
                        and stagger in (0, 1) and 1 <= limit <= 10**9):
                    raise ValueError
            except (KeyError, ValueError):
                return self.send(400, "text/plain", b"bad parameters")
            body = json.dumps(payload(s, c, seed, stagger, limit)).encode()
            self.send(200, "application/json", body)
        else:
            self.send(404, "text/plain", b"not found")

    def send(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Open {url}  (Ctrl+C to stop)")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
