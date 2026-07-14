#!/bin/zsh
# Double-click to launch the local transcriber.
cd "$(dirname "$0")"
( sleep 1 && open "http://localhost:8321" ) &
exec /usr/bin/python3 app.py
