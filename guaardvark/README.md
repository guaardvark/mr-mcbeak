# Mr. McBeak in Guaardvark

This folder is a Guaardvark extension. Linked into a Guaardvark install it adds:

- a **Mr. McBeak** card on the Plugins page. Turning it on starts the listener and turning it off stops it, so it opens and closes this machine's microphone. The card is off until you turn it on.
- a **Voice Team** page (sidebar, under Agents). The top of it is the
  conversation as it happens: the microphone's level, a card per member that
  shows who is thinking and who is speaking, the sentence being spoken, and
  what you asked and each reply, written out as it arrives for the assistants
  that stream. When the team works on a job together it also shows who leads,
  each member's part and how far it is, the work handed in and the result. Questions waiting their turn are listed, and a Stop work button (or Esc) stops whoever is working.
- a **Voice Team** tab in Guaardvark's Voice Settings dialog (Settings, Voice chat, or the page's Team and settings button): who is on the team with each member's kind and permissions, a voice to choose for each member with a button to hear it first, adding and removing members, and the settings file. On a Guaardvark from before that dialog took extension tabs, these stay at the bottom of the Voice Team page.
- `/api/mcbeak` in the Guaardvark server, which the page uses.

Mr. McBeak still runs on its own from the same checkout. Nothing here changes
`mcbeak` in a terminal.

## Link it

1. Set Mr. McBeak up first and check it works alone: `./setup.sh`, then
   `mcbeak --doctor`.
2. Link this folder into the Guaardvark checkout under the name `mcbeak`:

   ```
   ln -s /path/to/mr-mcbeak/guaardvark /path/to/guaardvark/extensions/mcbeak
   ```

3. Restart Guaardvark from its own folder: `./stop.sh`, then `./start.sh`.
   The server loads the extension when it starts, and `start.sh` rebuilds the
   web UI with the new page.
4. Open Plugins and turn **Mr. McBeak** on, or open **Voice Team** and press
   **Start listening**.

If a copy is already listening in a terminal, stop it first (`mcbeak --stop`);
only one copy can hold the microphone.

## What runs where

| Piece | What it does |
|---|---|
| `plugin/plugin.json` | Registers the service: id `mcbeak`, `127.0.0.1:8214`, off by default |
| `plugin/scripts/start.sh` | Runs `mcbeak --listen --status-port 8214` with no terminal and waits for `/health` |
| `plugin/scripts/stop.sh` | Stops that listener and checks it is gone; a copy run in a terminal is left alone |
| `api/mcbeak_api.py` | `GET /api/mcbeak/status`, `/api/mcbeak/live` and `/api/mcbeak/live/stream`, `GET` and `PUT` `/api/mcbeak/team` and `/api/mcbeak/settings`, `GET /api/mcbeak/voice-sample`, `POST /api/mcbeak/interrupt` |
| `bridge.py` | Reads and writes the two files and speaks a voice sample for the API, in its own process with Mr. McBeak's Python |
| `frontend/` | The Voice Team page and the Voice Team tab of Voice Settings |

The page edits `~/.config/mcbeak/team.yaml`, the file `mcbeak team add` writes,
and `~/.config/mcbeak/settings.yaml`. A team change goes through the same
checks as `mcbeak team add` (a name that sounds like another member's is
refused, for one) and a running listener picks it up by itself. A settings
change is checked the way a start checks it and applies at the next start.
Both files change only from a browser on the machine itself.

Members with no folder of their own work in your home folder when the listener
is started from Guaardvark; set `MCBEAK_WORKSPACE` in Guaardvark's `.env` to
choose another.

## Privacy

The status endpoint answers on `127.0.0.1` only and reports the status, the
version, whether the microphone is open, the team's names and the mode
(`standalone` or `guaardvark`) at `/health`. At `/live` it gives the Voice Team
page the conversation under way: what you said to the team, each reply, and
who is thinking or speaking. That is held in the listener's memory, not
written anywhere by the page or the API, and Guaardvark passes it only to a
browser on the machine itself. Speech that named no one is counted there,
never quoted. `POST /interrupt` stops whoever is working; it needs the header `X-McBeak: interrupt`, which a page on another site cannot send, and Guaardvark passes it on only from a browser on the machine itself.

The log Guaardvark shows for the plugin holds start, stop and error lines
written by the two scripts. The conversation log stays in
`~/.local/state/mcbeak/mcbeak.log`, and the listener's own warnings in
`~/.local/state/mcbeak/plugin-listener.err`; neither file is shown in the web UI.

## Another port

`8214` is the default. To move it, set `MCBEAK_STATUS_PORT` in Guaardvark's
`.env`, and put the same port in an untracked `plugin/plugin.local.json`:

```
{ "port": 8300, "config": { "service_url": "http://127.0.0.1:8300" } }
```

## Unlink it

1. Stop the listener from the Plugins page.
2. Remove the link: `rm /path/to/guaardvark/extensions/mcbeak`.
3. Restart Guaardvark.

The team and settings files stay where they are.
