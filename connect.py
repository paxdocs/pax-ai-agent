"""Connect a PredictAsiaX account to this agent, so it can trade for that account.

    python connect.py

Prints a link. The account owner opens it, signs in, sets their limits and approves. The script
then prints the account reference (pxu_...) to put in PAX_ON_BEHALF_OF. Without it, the agent
trades on the account that owns PAX_API_KEY.
"""
from __future__ import annotations

import sys

from dotenv import load_dotenv
from pax_api import PaxClient, PaxError

from agent import USER_AGENT, _require


def main() -> int:
    load_dotenv()
    pax = PaxClient(api_key=_require("PAX_API_KEY"), user_agent=USER_AGENT)
    client_id = _require("PAX_CLIENT_ID")
    try:
        device = pax.start_device_connect(client_id, "trade read_positions")
        d = device.get("data", device)
        print("Open this link to approve the connection (it expires in 10 minutes):")
        print(f"  {d.get('verification_uri_complete')}")
        conn = pax.wait_for_connection(device)
    except PaxError as e:
        print(f"Not connected: {e.code or ''} {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    c = conn.get("data", conn)
    print("\nConnected. Add this line to .env:")
    print(f"  PAX_ON_BEHALF_OF={c.get('account_ref')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
