# Sourced: asks macOS for a permission: "yes", "no", or "no answer" when it
# hangs, as it does for an add-on it cannot load.
ask_right() {
  local pid n
  security authorize -u "$1" >/dev/null 2>&1 & pid=$!
  for n in $(seq 60); do
    if ! kill -0 "$pid" 2>/dev/null; then
      if wait "$pid"; then echo yes; else echo no; fi
      return 0
    fi
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  echo "no answer"
}
