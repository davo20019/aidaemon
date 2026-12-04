/* The aidaemon e-ink page: pairs with the owner's daemon through a bridge,
   then shows chats and approvals over an end-to-end encrypted channel
   (crates/aidaemon-bridge-proto/SPEC.md). Chrome 80 (Kindle Scribe): no
   optional chaining, no top-level await, no WebAssembly.

   Everything from the daemon is shown with textContent only: chats, cards
   and diffs carry text from emails and websites, never trusted as HTML. */
(function () {
  'use strict';

  if (window.location.protocol === 'http:' && window.location.hostname !== 'localhost' &&
      window.location.hostname !== '127.0.0.1') {
    window.location.replace('https://' + window.location.host + window.location.pathname);
    return;
  }

  var B = window.AidaemonBridgeProto;
  var CONFIG = window.AIDAEMON_EINK_CONFIG || {};
  var BRIDGE = String(CONFIG.bridge || '').replace(/\/+$/, '');
  // Where the owner's app opens a scanned pairing code (self-hosters: their
  // own web app's /pair-eink).
  var PAIR_URL = String(CONFIG.pair_url || 'https://app.aidaemon.ai/pair-eink');
  var enc = new TextEncoder();
  var dec = new TextDecoder();

  // ---------------------------------------------------------------- storage
  var DB_NAME = 'aidaemon-eink';
  var STORE = 'state';

  function openDb() {
    return new Promise(function (resolve, reject) {
      var req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = function () { req.result.createObjectStore(STORE); };
      req.onerror = function () { reject(req.error); };
      req.onsuccess = function () { resolve(req.result); };
    });
  }
  function dbGet(key) {
    return openDb().then(function (db) {
      return new Promise(function (resolve, reject) {
        var req = db.transaction(STORE, 'readonly').objectStore(STORE).get(key);
        req.onsuccess = function () { resolve(req.result); };
        req.onerror = function () { reject(req.error); };
      });
    });
  }
  function dbPut(key, value) {
    return openDb().then(function (db) {
      return new Promise(function (resolve, reject) {
        var req = db.transaction(STORE, 'readwrite').objectStore(STORE).put(value, key);
        req.onsuccess = function () { resolve(); };
        req.onerror = function () { reject(req.error); };
      });
    });
  }

  // What the last visit showed, so a reopened page has something on screen
  // at once (marked with its time) while it refreshes. Per device only;
  // a private window or cleared storage just starts empty.
  var CACHE_KEY = 'aidaemon-eink-last';
  function cacheLoad() {
    try { return JSON.parse(localStorage.getItem(CACHE_KEY) || 'null'); } catch (e) { return null; }
  }
  // What is kept on the device at rest: an approval's summary and risk, never
  // its exact request (a command line can carry a secret); the approval view
  // reads that live.
  function cacheable(snapshot) {
    if (!snapshot || !snapshot.pending_approvals) return snapshot;
    var copy = {};
    Object.keys(snapshot).forEach(function (k) { copy[k] = snapshot[k]; });
    copy.pending_approvals = snapshot.pending_approvals.map(function (a) {
      return { id: a.id, summary: a.summary, risk: a.risk, requested_at_ms: a.requested_at_ms,
               session_id: a.session_id, kind: a.kind, options: a.options,
               expires_at_ms: a.expires_at_ms, channel: a.channel };
    });
    return copy;
  }
  function cacheClear() {
    try { localStorage.removeItem(CACHE_KEY); } catch (e) { /* blocked */ }
  }
  function cacheSave(snapshot) {
    try { localStorage.setItem(CACHE_KEY, JSON.stringify({ at: Date.now(), snapshot: cacheable(snapshot) })); } catch (e) { /* full or blocked */ }
  }

  // -------------------------------------------------------------------- dom
  function $(id) { return document.getElementById(id); }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  // Symbols the Kindle's fonts lack (they draw as empty boxes): emoji
  // outside the basic plane, media-control symbols, emoji presentation
  // selectors. Machine format: Unicode ranges.
  function drawable(text) {
    return String(text)
      .replace(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g, '')
      .replace(/[\u23E9-\u23FA\uFE0F\u200D]/g, '');
  }

  // A little Markdown, built from DOM nodes and text only (never HTML):
  // headings lose their #, **bold** and `code` show as such, lines stay.
  function richText(container, text) {
    // Links show as their text (no links leave this page); bullets as •.
    var lines = drawable(text)
      .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
      .split('\n')
      .map(function (line) { return line.replace(/^(\s*)[*-]\s+/, '$1\u2022 '); });
    lines.forEach(function (line, i) {
      if (i) container.appendChild(document.createElement('br'));
      var heading = /^\s{0,3}#{1,6}\s+/.exec(line);
      if (heading) line = line.slice(heading[0].length);
      var parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/);
      parts.forEach(function (part) {
        if (!part) return;
        var node;
        if (/^\*\*[^*]+\*\*$/.test(part)) node = el('b', null, part.slice(2, -2));
        else if (/^`[^`]+`$/.test(part)) node = el('code', null, part.slice(1, -1));
        else node = document.createTextNode(part);
        if (heading && node.nodeType === 3) { var b = el('b'); b.appendChild(node); node = b; }
        container.appendChild(node);
      });
    });
  }

  function note(text) { $('global-note').textContent = text || ''; }
  function busyButton(idOrEl, label) {
    var button = typeof idOrEl === 'string' ? $(idOrEl) : idOrEl;
    if (!button) return function () {};
    var original = button.textContent;
    button.disabled = true;
    button.textContent = label;
    return function () {
      button.textContent = original;
      button.disabled = false;
    };
  }
  // The link's state in plain words (connect() and the rest pass a key).
  var LINK_WORD = { connecting: 'Connecting…', connected: 'Connected', offline: 'Offline – tap Refresh',
    'not paired': 'Not paired' };
  function setLink(text) {
    var node = $('link-state');
    setText(node, LINK_WORD[text] || text);
    var offline = text === 'offline';
    if (node.disabled !== !offline) node.disabled = !offline;
    var cls = offline ? 'linktag linktag-offline' : 'linktag';
    if (node.className !== cls) node.className = cls;
  }
  // Set a text only when it changes (each change redraws on e-ink).
  function setText(node, text) { if (node.textContent !== text) node.textContent = text; }
  function timeOf(ms) {
    if (!ms) return '';
    var d = new Date(ms), h = d.getHours(), m = d.getMinutes();
    return ((h % 12) || 12) + ':' + (m < 10 ? '0' : '') + m + (h < 12 ? ' AM' : ' PM');
  }
  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  // When something happened: "3:15 PM" today, "Yesterday 3:15 PM",
  // "Nov 21" this year, "Nov 21, 2025" before. Days are the Kindle's own
  // midnights (built from the date, so a daylight-saving change is right).
  function whenOf(ms) {
    if (!ms) return '';
    var d = new Date(ms), now = new Date();
    var today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    var yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1).getTime();
    if (ms >= today) return timeOf(ms);
    if (ms >= yesterday) return 'Yesterday ' + timeOf(ms);
    var day = MONTHS[d.getMonth()] + ' ' + d.getDate();
    return d.getFullYear() === now.getFullYear() ? day : day + ', ' + d.getFullYear();
  }

  // ------------------------------------------------------------ plain words
  // The daemon's typed values (snake_case) as the owner reads them.
  function plainWord(value) {
    var s = String(value || '').replace(/_/g, ' ');
    return s.charAt(0).toUpperCase() + s.slice(1);
  }
  var RISK_WORD = { low: 'Low risk', medium: 'Medium risk', high: 'High risk', critical: 'Critical risk' };
  function riskWord(risk) { return RISK_WORD[risk] || plainWord(risk); }
  // ApprovalKind (client-protocol), plus tool-style names a card may carry.
  var KIND_WORD = {
    command: 'Allow an action', goal_confirmation: 'Confirm a scheduled goal',
    autopilot_confirmation: 'Confirm an Autopilot setting', handoff: 'Something for you to do',
    write_file: 'Write a file', edit_file: 'Change a file', read_file: 'Read a file', delete_file: 'Delete a file',
    run_command: 'Run a command', terminal: 'Run a command', web_fetch: 'Fetch a web page', send_email: 'Send an email'
  };
  function kindWord(kind) { return KIND_WORD[kind] || plainWord(kind); }
  var CHANNEL_WORD = {
    app: 'App', telegram: 'Telegram', kindle: 'Kindle', eink: 'Kindle', slack: 'Slack', discord: 'Discord',
    whatsapp: 'WhatsApp', signal: 'Signal', imessage: 'iMessage', email: 'Email', sms: 'SMS', matrix: 'Matrix',
    web: 'Web', cli: 'Terminal', watch: 'Watch'
  };
  function channelWord(channel) { return CHANNEL_WORD[String(channel || '').toLowerCase()] || plainWord(channel); }
  // An error as a sentence: the channel's own technical ones (socketTo,
  // makeLink) in plain words; the daemon's messages, already plain, as
  // they are, after `what` ("Could not refresh") when given.
  function plainError(e, what) {
    if (e && e.code === 'no_model') return NO_MODEL;
    if (isPreV2Answer(e)) return 'AIDaemon on your computer, or the bridge, is too old for this page. Update AIDaemon, then try again.';
    var m = String((e && e.message) || e || '');
    if (/^closed \(\d+\)$/.test(m) || m === 'unexpected message from the bridge') {
      return 'Lost the connection to your computer. Tap Refresh.';
    }
    if (m === 'Could not reach the bridge') return 'Could not connect. Check the Kindle’s Wi-Fi, then tap Refresh.';
    if (m === 'timed out') return 'Your computer did not answer in time. Tap Refresh to try again.';
    if (m === 'Sign-in refused') return 'Your computer did not let this Kindle sign in. If this keeps happening, pair it again.';
    if (/^Refused \(\d+\)$/.test(m)) return 'Your computer turned that down. Try again.';
    if (m === 'Could not load a file') return 'Could not load that file.';
    return what ? what + ': ' + m : m;
  }

  // What a reader is told when AIDaemon has no model to answer with (the
  // notice in the conversation says the same; index.html).
  var NO_MODEL = 'No AI model is connected, so AIDaemon cannot answer here yet.';

  // The notice above the composer: a conversation AIDaemon itself answers
  // (not one set to a coding agent), on a daemon that said it has no model.
  function renderModelNotice() {
    var needs = overview.model_connected === false && hasScope('chat') &&
      !(current.session && current.session.agent);
    var cls = needs ? 'notice' : 'notice hidden';
    if ($('convo-model').className !== cls) $('convo-model').className = cls;
  }

  var TAB_OF = { pair: null, reader: null, chat: 'chat', convo: 'chat', code: 'code', newcode: 'code', run: 'code',
    approvals: 'approvals', approval: 'approvals', confirm: 'approvals', terminal: 'terminal', term: 'terminal', newterm: 'terminal' };
  var current = { view: 'chat', session: null, approval: null, run: null, runStack: [], runBack: 'code',
    historyRuns: {}, readerFrom: 'convo' };
  // Bumped by each load of a screen, so an older load that finishes late
  // never adds to what a newer one drew.
  var loads = { history: 0, chats: 0, code: 0, run: 0 };

  // A conversation (or a run/reader opened from one) belongs to its tab.
  function tabFor(view) {
    if (view === 'convo') return current.from || 'chat';
    if (view === 'run') return current.runBack === 'convo' ? (current.from || 'chat') : 'code';
    if (view === 'reader') return tabFor(current.readerFrom || 'convo');
    return TAB_OF[view];
  }

  function show(view, replaceRoute) {
    if (markup.on && view !== 'reader') stopMarkup();
    if (current.view === 'convo' && view !== 'convo') {
      current.convoScroll = window.scrollY;
      $('convo-note').textContent = '';
    }
    if (view !== current.view) note('');
    if (view !== 'convo') stopWatching();
    if (view !== 'term') stopTermWatch();
    if (view === 'approvals') startApprovalPolling();
    else stopApprovalPolling();
    current.view = view;
    var views = document.querySelectorAll('.view');
    for (var i = 0; i < views.length; i++) views[i].className = 'view';
    $('view-' + view).className = 'view active';
    $('tabs').style.display = view === 'pair' ? 'none' : 'flex';
    var tabs = document.querySelectorAll('.tab');
    for (var j = 0; j < tabs.length; j++) {
      var hidden = tabs[j].classList.contains('hidden') ? ' hidden' : '';
      tabs[j].className = (tabs[j].getAttribute('data-view') === tabFor(view) ? 'tab active' : 'tab') + hidden;
      tabs[j].setAttribute('aria-selected', tabs[j].getAttribute('data-view') === tabFor(view) ? 'true' : 'false');
    }
    window.scrollTo(0, 0);
    remember(view, replaceRoute);
  }

  // ---------------------------------------------------------------- address
  // Each screen has its own address after '#' (it never leaves the Kindle),
  // so a reload comes back to the same tab or conversation and the
  // browser's back button steps back: #chat, #code, #approvals,
  // #chat/<conversation>, #code/<conversation>.
  function routeOf(view) {
    if (view === 'convo' && current.session && current.session.id) {
      return '#' + (current.from || 'chat') + '/' + encodeURIComponent(current.session.id);
    }
    if (view === 'convo') return '#chat/new';
    if (view === 'newcode') return '#code/new';
    if (view === 'newterm') return '#terminal/new';
    if (view === 'term' && current.terminal) return '#terminal/' + encodeURIComponent(current.terminal.id);
    if (view === 'terminal') return '#terminal';
    if (view === 'chat' || view === 'code' || view === 'approvals') return '#' + view;
    return null;
  }

  function remember(view, replaceRoute) {
    var route = routeOf(view);
    if (!route || !window.history || !history.pushState) return;
    if (route !== window.location.hash) {
      if (!replaceRoute && (view === 'convo' || view === 'newcode')) {
        history.pushState({ einkBack: true }, '', route);
      } else {
        history.replaceState(replaceRoute ? history.state : null, '', route);
      }
    }
    current.pushed = !!(history.state && history.state.einkBack);
  }

  // Go where the address says (on load, and when the back button changes it).
  function followRoute() {
    var t = /^#terminal(?:\/(.+))?$/.exec(window.location.hash || '');
    if (t) {
      if (t[1] === 'new') { openNewTerm(); return true; }
      if (t[1]) { openTerm({ id: decodeURIComponent(t[1]) }); return true; }
      show('terminal');
      return false;
    }
    var m = /^#(chat|code|approvals)(?:\/(.+))?$/.exec(window.location.hash || '');
    if (!m) { show('chat'); return false; }
    // A form to start something new (no conversation id is "new").
    if (m[2] === 'new' && m[1] === 'code') { openNewCode(); return true; }
    if (m[2] === 'new' && m[1] === 'chat') { openChat(null, 'chat'); return true; }
    if (m[2] && m[1] !== 'approvals') {
      var id = decodeURIComponent(m[2]);
      var known = null;
      var last = cacheLoad();
      ((last && last.snapshot && last.snapshot.sessions) || []).forEach(function (s) { if (s.id === id) known = s; });
      openChat(known || { id: id, title: '' }, m[1]);
      return true;
    }
    show(m[1]);
    return false;
  }

  // ------------------------------------------------------------- the channel
  // One WebSocket to the bridge, one request at a time (SPEC §8).
  var link = null;
  // What the last sign-in said this device may approve up to: a Risk
  // ('medium' for a new e-ink device, more if the owner gave it more),
  // 'none' for no limit, null before any sign-in.
  var riskCeiling = null;
  // What scopes the last sign-in granted ('observe', 'chat', 'approve');
  // null before any sign-in.
  var deviceScopes = null;

  function hasScope(scope) {
    return !deviceScopes || deviceScopes.indexOf(scope) >= 0;
  }

  function applyScopes() {
    // Terminals only for a reader the owner allowed them (never assumed
    // before a sign-in says so).
    var terminals = !!deviceScopes && deviceScopes.indexOf('terminal') >= 0;
    // A class, not an inline style: the page's content policy allows
    // styles from its stylesheet only, so an inline style attribute is
    // ignored (and the tab showed until a sign-in hid it).
    $('tab-terminal').classList.toggle('hidden', !terminals);
    var canChat = hasScope('chat');
    var newBtnCls = canChat ? 'btn btn-strong' : 'btn btn-strong hidden';
    if ($('btn-new-chat').className !== newBtnCls) $('btn-new-chat').className = newBtnCls;
    if ($('btn-new-code').className !== newBtnCls) $('btn-new-code').className = newBtnCls;
    var roCls = canChat ? 'muted hidden' : 'muted';
    if ($('convo-readonly').className !== roCls) $('convo-readonly').className = roCls;
    var modesCls = canChat ? 'modes' : 'modes hidden';
    if ($('convo-modes').className !== modesCls) $('convo-modes').className = modesCls;
    if (!canChat) {
      replyTo(null);
      $('convo-text').className = 'hidden';
      if (writing.form === 'convo') $('write-box').className = 'hidden';
    } else if (writing.form === 'convo') {
      $('convo-text').className = writing.mode === 'type' ? '' : 'hidden';
      $('write-box').className = writing.mode === 'write' ? '' : 'hidden';
    }
    inlineSig = null;
    renderInlineApprovals();
  }

  function socketTo(url) {
    var ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    var inbox = [];
    var waiters = [];
    var closed = null;
    var closeCode = 0;
    // The close as an error; `closeCode` is the WebSocket close code (1009:
    // the bridge refused a frame over its limit).
    function closedError() {
      var e = new Error(closed);
      e.closeCode = closeCode;
      return e;
    }
    ws.onmessage = function (ev) {
      var item = typeof ev.data === 'string' ? { text: ev.data } : { bytes: new Uint8Array(ev.data) };
      if (waiters.length) waiters.shift().resolve(item); else inbox.push(item);
    };
    ws.onclose = function (ev) {
      closed = 'closed (' + ev.code + ')';
      closeCode = ev.code;
      while (waiters.length) waiters.shift().reject(closedError());
    };
    return {
      ws: ws,
      opened: new Promise(function (resolve, reject) {
        ws.onopen = function () { resolve(); };
        ws.onerror = function () { reject(new Error('Could not reach the bridge')); };
      }),
      next: function (ms) {
        if (inbox.length) return Promise.resolve(inbox.shift());
        if (closed) return Promise.reject(closedError());
        return new Promise(function (resolve, reject) {
          var w = { resolve: resolve, reject: reject };
          waiters.push(w);
          if (ms) {
            setTimeout(function () {
              var i = waiters.indexOf(w);
              if (i >= 0) { waiters.splice(i, 1); reject(new Error('timed out')); }
            }, ms);
          }
        });
      },
      send: function (bytes) { ws.send(bytes); },
      close: function () { try { ws.close(); } catch (e) { /* gone */ } }
    };
  }

  async function nextBytes(sock, ms) {
    var item = await sock.next(ms);
    if (!item.bytes) throw new Error('unexpected message from the bridge');
    return item.bytes;
  }

  function makeLink(sock, channel, pinned) {
    var nextId = 1;
    var busy = Promise.resolve();
    var token = null;
    var tokenExpires = 0;
    async function raw(method, path, body, auth) {
      var requestId = nextId++;
      var headers = [['content-type', 'application/json']];
      if (auth) headers.push(['authorization', 'Bearer ' + auth]);
      var bytes = B.encodeRequest({
        requestId: requestId, method: method, pathAndQuery: path, headers: headers,
        body: method === 'GET' ? new Uint8Array(0) : enc.encode(JSON.stringify(body))
      });
      var frames = await channel.sealer.sealMessage(bytes);
      for (var i = 0; i < frames.length; i++) sock.send(frames[i]);
      for (;;) {
        var msg = await channel.opener.open(await nextBytes(sock, 60000));
        if (!msg) continue;
        var m = B.decodeFromDaemon(msg);
        if (m.type !== 'response' || m.requestId !== requestId) continue;
        var json = null;
        var type = B.header(m, 'content-type') || '';
        if (type.indexOf('json') >= 0) {
          try { json = JSON.parse(dec.decode(m.body)); } catch (e) { json = null; }
        }
        return { status: m.status, json: json, body: m.body, type: type };
      }
    }
    async function signIn() {
      var deviceHex = B.toHex(await B.deviceId(await B.exportPoint(pinned.key.publicKey)));
      var ch = await raw('POST', '/client/v1/sessions/challenge', { device_id: pinned.device, endpoint: deviceHex });
      if (ch.status !== 200 || !ch.json) { if (ch.status === 401 || ch.status === 403) cacheClear(); throw new Error('Sign-in refused'); }
      var audience = 'bridge:' + pinned.daemonId;
      var message = 'aidaemon-client-v2:' + ch.json.challenge_id + ':' + ch.json.nonce + ':' + audience + ':' + deviceHex;
      var sig = new Uint8Array(await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, pinned.key.privateKey, enc.encode(message)));
      var grant = await raw('POST', '/client/v1/sessions', {
        challenge_id: ch.json.challenge_id, signature: base64url(sig), audience: audience
      });
      if (grant.status !== 200 || !grant.json || !grant.json.access_token) { if (grant.status === 401 || grant.status === 403) cacheClear(); throw new Error('Sign-in refused'); }
      token = grant.json.access_token;
      tokenExpires = grant.json.expires_at_ms || 0;
      // The highest risk this device may approve (AccessGrant.risk_ceiling,
      // from the device's record; absent: no limit) and its scopes.
      riskCeiling = grant.json.risk_ceiling || 'none';
      deviceScopes = Array.isArray(grant.json.scopes) ? grant.json.scopes : null;
      applyScopes();
    }
    function run(job) {
      var result = busy.then(job);
      busy = result.catch(function () {});
      return result;
    }
    return {
      // A command: its result, or throws the daemon's error message.
      command: function (command) {
        return run(async function () {
          if (!token || Date.now() > tokenExpires - 60000) await signIn();
          var requestId = 'k' + Date.now() + '-' + Math.floor(Math.random() * 1e9);
          var reply = await raw('POST', '/client/v1/commands',
            { type: 'command', request_id: requestId, command: command }, token);
          var frame = reply.json || {};
          if (frame.type === 'error' || reply.status !== 200) {
            var error = frame.error || {};
            var failed = new Error(error.message || 'Refused (' + reply.status + ')');
            failed.code = error.code;
            throw failed;
          }
          return frame.result;
        });
      },
      // A message's file (its signed link), as bytes, through the channel.
      file: function (path) {
        return run(async function () {
          if (!token || Date.now() > tokenExpires - 60000) await signIn();
          var reply = await raw('GET', path, {}, token);
          if (reply.status !== 200) throw new Error('Could not load a file');
          return { body: reply.body, type: reply.type };
        });
      },
      close: function () { sock.close(); }
    };
  }

  function base64url(bytes) {
    var s = '';
    for (var i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }

  // Whether a handshake failed the way a daemon or bridge from before v2
  // (hybrid ML-KEM) answers a v2 HELLO: the old daemon sends a v1 ABORT,
  // read as a 'Version' error naming version 1; the old bridge closes on
  // the HELLO's size (1009). Typed fields only.
  function isPreV2Answer(e) {
    if (!e) return false;
    if (e.code === 'Version' && e.version === B.VERSION_1) return true;
    return e.closeCode === 1009;
  }

  // One session handshake in `version`; the socket is closed on failure.
  async function handshakeAs(pinned, version) {
    var sock = socketTo(BRIDGE + '/v1/connect?route=' + pinned.routeId);
    try {
      await sock.opened;
      var session = new B.PageSession({ deviceKey: pinned.key, identityPub: B.fromHex(pinned.identityPub), version: version });
      sock.send(await session.hello());
      var reply = await session.onReply(await nextBytes(sock, 30000));
      sock.send(reply.finish);
      var channel = await session.onReady(await nextBytes(sock, 30000));
      return { sock: sock, channel: channel };
    } catch (e) {
      sock.close();
      throw e;
    }
  }

  // Downgrade protection: the page speaks v2 (hybrid P-256 + ML-KEM-768)
  // and falls back to v1 only for a daemon it has never had a v2 session
  // with (`pinned.v2` unset: paired before v2), and only when the v2 try
  // was answered the way a pre-v2 daemon or bridge answers. Once a v2
  // session (or pairing) succeeds, `pinned.v2` is stored and v1 is never
  // tried again for that daemon, whatever a relay sends.
  async function connect(pinned) {
    setLink('connecting');
    var done;
    try {
      done = await handshakeAs(pinned, B.VERSION_2);
    } catch (e) {
      if (pinned.v2 || !isPreV2Answer(e)) throw e;
      done = await handshakeAs(pinned, B.VERSION_1);
    }
    if (done.channel.version === B.VERSION_2 && !pinned.v2) {
      pinned.v2 = true;
      try { await dbPut('pinned', pinned); } catch (e) { /* blocked: recorded next time */ }
    }
    var sock = done.sock;
    sock.ws.addEventListener('close', function () { link = null; setLink('offline'); });
    setLink('connected');
    return makeLink(sock, done.channel, pinned);
  }

  async function ensureLink() {
    if (link) return link;
    var pinned = await dbGet('pinned');
    if (!pinned) { show('pair'); throw new Error('Not paired'); }
    link = await connect(pinned);
    return link;
  }

  // ---------------------------------------------------------------- pairing
  async function pair() {
    var ready = busyButton('btn-pair', 'Pairing…');
    $('pair-note').textContent = '';
    cacheClear();
    try {
      var key = await B.generateDeviceKey();
      var nameplate = B.generateNameplate();
      var secret = B.generateSecret();
      var deviceId = await B.deviceId(await B.exportPoint(key.publicKey));
      var code = nameplate + secret + base32First5(deviceId);
      $('pair-code').textContent = code.match(/.{1,5}/g).join('-');
      $('pair-check').textContent = await checkCode(nameplate, secret);
      var link = PAIR_URL + '#n=' + nameplate + '&s=' + secret + '&k=' + B.toHex(deviceId);
      if (window.AidaemonQr) window.AidaemonQr.drawToCanvas($('pair-qr'), link, 5);
      $('pair-code-box').style.display = 'block';
      var sock = socketTo(BRIDGE + '/v1/wait?nameplate=' + nameplate);
      await sock.opened;
      var joined = await sock.next(600000);
      if (!joined.text || JSON.parse(joined.text).type !== 'joined') throw new Error('unexpected message');
      $('pair-status').textContent = 'Your daemon answered. Pairing…';
      // Pairing is v2 only (no fallback): a daemon too old for v2 cannot
      // pair this page, and its pairing is then marked v2 for good.
      var pairing = new B.PagePairing({ deviceKey: key, deviceName: 'Kindle', secret: secret, version: B.VERSION_2 });
      sock.send(await pairing.hello());
      var r = await pairing.onReply(await nextBytes(sock, 30000));
      sock.send(r.finish);
      var msg = null;
      while (!msg) msg = await r.opener.open(await nextBytes(sock, 30000));
      var paired = await B.parsePairedControl(msg, r.identityPub);
      var pinned = {
        key: key, identityPub: B.toHex(r.identityPub), routeId: paired.routeId,
        daemonId: paired.daemonId, device: paired.device, v2: true
      };
      await dbPut('pinned', pinned);
      sock.close();
      $('pair-status').textContent = 'Paired.';
      link = await connect(pinned);
      show('chat');
      refreshAll();
    } catch (e) {
      $('pair-note').textContent = 'Pairing did not finish (' + plainError(e) + '). Tap Pair to start again.';
      $('pair-code-box').style.display = 'none';
    } finally {
      ready();
    }
  }

  // The check code the owner's app asks for after a scan: the first 4
  // Crockford characters of SHA-256("aidaemon-eink-check-v1" ‖ nameplate ‖
  // secret) (aidaemon-client-core computes the same).
  async function checkCode(nameplate, secret) {
    var digest = new Uint8Array(await crypto.subtle.digest('SHA-256',
      enc.encode('aidaemon-eink-check-v1' + nameplate + secret)));
    return base32First5(digest).slice(0, 4);
  }

  // The first 5 bytes of the device id as 8 Crockford Base32 characters.
  function base32First5(bytes) {
    var bits = 0, value = 0, out = '';
    for (var i = 0; i < 5; i++) {
      value = (value << 8) | bytes[i];
      bits += 8;
      while (bits >= 5) {
        out += B.CROCKFORD[(value >>> (bits - 5)) & 31];
        bits -= 5;
      }
      value &= (1 << bits) - 1;
    }
    return out;
  }

  // ------------------------------------------------------------------- chat
  var sessions = [];
  // Project ids whose project has a folder (read once per connection).
  var folderProjects = null;

  // The app's rule (aidaemon-client-core's Client::is_coding): a
  // conversation works on code when it is set to a coding agent, is in a
  // project with a folder, or a coding agent ran in it.
  function isCoding(s) {
    if (s.agent) return true;
    return !!(s.project_id && folderProjects && folderProjects[s.project_id]);
  }

  // What each list last drew, so a refresh that brings the same rows (a
  // tab switch, mostly) leaves it alone: e-ink redraws every change.
  var listSigs = { chat: null, running: null, done: null, approvals: null };
  function listSig(rows) { return JSON.stringify(rows); }

  function sortedSessions(list) {
    return (list || []).filter(function (s) { return !s.archived; }).sort(function (a, b) {
      return (b.last_activity_ms || 0) - (a.last_activity_ms || 0);
    });
  }

  function renderChats() {
    var all = ofKind('chat');
    sessions = all.slice(0, shown.chat);
    moreButton('chat', all.length);
    var ul = $('chat-list');
    // The same rows as on screen: leave the list alone (e-ink).
    var sig = listSig(sessions.map(function (s) { return [s.id, s.title, s.channel, whenOf(s.last_activity_ms)]; }));
    if (sig === listSigs.chat) return;
    listSigs.chat = sig;
    clear(ul);
    sessions.forEach(function (s) {
      var li = el('li');
      var b = el('button', 'item');
      b.type = 'button';
      b.appendChild(el('span', 'title', s.title || 'Untitled chat'));
      b.appendChild(el('span', 'meta', channelWord(s.channel) + ' · ' + whenOf(s.last_activity_ms)));
      b.addEventListener('click', function () { openChat(s); });
      li.appendChild(b);
      ul.appendChild(li);
    });
    if (!sessions.length) ul.appendChild(el('li', 'empty muted', 'No chats yet.'));
  }

  var blobUrls = [];

  // Pictures sent from this page (handwriting, marks) by attachment id, as
  // blob: URLs, so the conversation shows them without fetching them back.
  var localPictures = {};
  var localOrder = [];
  function keepLocalPicture(id, base64) {
    if (!id) return;
    try {
      var bin = atob(base64);
      var bytes = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      localPictures[id] = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
      localOrder.push(id);
    } catch (e) { return; }
    while (localOrder.length > 12) {
      var old = localOrder.shift();
      URL.revokeObjectURL(localPictures[old]);
      delete localPictures[old];
    }
  }

  // Pictures in messages (handwriting, screenshots), one at a time through
  // the channel, shown as blob: URLs (the content policy allows those).
  async function loadImages(images, mine) {
    for (var i = 0; i < images.length; i++) {
      if (mine !== loads.history) return;
      // A picture this page just sent shows from its own copy, at once.
      if (images[i].id && localPictures[images[i].id]) { images[i].img.src = localPictures[images[i].id]; continue; }
      try {
        var path = images[i].url.replace(/^https?:\/\/[^\/]+/, '');
        var f = await (await ensureLink()).file(path);
        var url = URL.createObjectURL(new Blob([f.body], { type: f.type || 'image/png' }));
        blobUrls.push(url);
        images[i].img.src = url;
      } catch (e) {
        images[i].img.alt = 'Could not load the picture';
      }
    }
  }

  // The agent the composer addresses (send_message's in_run), until
  // cancelled or another conversation opens.
  function replyTo(r) {
    current.replyThread = r ? (r.thread || r.id) : null;
    $('reply-to').className = r ? 'reply-to' : 'reply-to hidden';
    setText($('reply-to-label'), r ? 'Replying to ' + (r.agent || 'the agent') : '');
    if (r) {
      $('convo-note').textContent = '';
      if (writing.mode !== 'write') $('convo-text').focus();
      window.scrollTo(0, document.body.scrollHeight);
    }
  }

  async function openChat(s, from, started) {
    replyTo(null);
    stopWatching();
    if (writing.form !== 'convo') setMode('type', 'convo');
    current.session = s;
    current.historyLimit = 8;
    current.historySig = null;
    current.from = from || 'chat';
    $('convo-title').textContent = (s && s.title) || (s && s.id ? 'Conversation' : 'New chat');
    $('convo-note').textContent = '';
    renderModelNotice();
    show('convo', started);
    inlineSig = null;
    renderInlineApprovals();
    current.toEnd = true;
    if (s && s.id && (started || conversationActive(s.id))) watchConversation(s.id, !started, false, started);
    await loadHistory();
  }

  function conversationActive(id) {
    return overview.running_tasks.some(function (t) { return t.session_id === id; }) ||
      overview.pending_approvals.some(function (a) { return a.session_id === id; });
  }

  async function resumeConversation(expectWork) {
    var session = current.session;
    var scroll = current.convoScroll;
    current.toEnd = false;
    renderModelNotice();
    show('convo');
    renderInlineApprovals();
    window.scrollTo(0, scroll);
    var restored = window.scrollY;
    // Check for work that may have started while the detail screen was open.
    if (session && session.id) watchConversation(session.id, !expectWork && conversationActive(session.id), true);
    try {
      await loadHistory();
      if (current.view === 'convo' && current.session === session && window.scrollY === restored) {
        window.scrollTo(0, scroll);
      }
    } catch (e) {
      if (current.view === 'convo' && current.session === session && !$('convo-note').textContent) {
        $('convo-note').textContent = plainError(e);
      }
    }
  }



  // How much of a message shows in the conversation; the rest is a tap
  // away in the reader, where it pages a screen at a time.
  var PREVIEW_LINES = 6;
  var PREVIEW_CHARS = 420;

  function preview(text) {
    var lines = String(text || '').split('\n').filter(function (l, i, all) {
      return l.trim() || (i > 0 && all[i - 1].trim());
    });
    var cut = lines.slice(0, PREVIEW_LINES).join('\n');
    if (cut.length > PREVIEW_CHARS) cut = cut.slice(0, cut.lastIndexOf(' ', PREVIEW_CHARS) > 200 ? cut.lastIndexOf(' ', PREVIEW_CHARS) : PREVIEW_CHARS);
    var whole = lines.join('\n');
    return { text: cut.length < whole.length ? cut.replace(/\s+$/, '') + ' \u2026' : whole, more: cut.length < whole.length };
  }

  // A message body: a short one whole, a long one previewed with Read all.
  // `target` is where pen marks on it go (see markupTarget); none, no Mark up.
  function messageBody(container, text, from, target) {
    var p = preview(text);
    var body = el('div', 'msg-text');
    richText(body, p.text);
    container.appendChild(body);
    if (p.more) {
      var more = el('button', 'btn btn-small', 'Read all \u25b8');
      more.type = 'button';
      more.addEventListener('click', function () { openReader(text, from, target); });
      container.appendChild(more);
    }
    if (target && hasScope('chat')) {
      var mark = el('button', 'btn btn-small', '\u270e Mark up');
      mark.type = 'button';
      mark.addEventListener('click', function () { openReader(text, from, target, true); });
      container.appendChild(mark);
    }
  }

  var readerReturn = 0;
  function openReader(text, from, target, marking) {
    current.readerFrom = current.view === 'run' ? 'run' : 'convo';
    current.readerTarget = target && hasScope('chat') ? target : null;
    readerReturn = window.pageYOffset;
    $('reader-from').textContent = from || '';
    var body = $('reader-body');
    clear(body);
    richText(body, text);
    $('btn-markup').className = current.readerTarget ? 'btn' : 'btn hidden';
    show('reader');
    readerPage();
    if (marking && current.readerTarget) startMarkup();
  }

  // A screen at a time, keeping two lines from the last one (while marking
  // up, a screen is what the ink layer covers, above the taller pager).
  function pageStep() {
    if (markup.on) return Math.max(200, $('markup-ink').height - 40);
    return Math.max(200, window.innerHeight - 140);
  }

  function pageBy(direction) {
    window.scrollBy(0, direction * pageStep());
    readerPage();
    if (markup.on) redrawInk();
  }

  // "Page N of M" from where the reader is scrolled to, and no Previous on
  // the first page or Next on the last.
  function readerPage() {
    if (current.view !== 'reader') return;
    var step = pageStep();
    var last = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
    var at = window.pageYOffset;
    var pages = 1 + Math.ceil(last / step);
    // At the end is the last page even when the last step was a short one.
    var page = at >= last - 2 ? pages : Math.min(pages, 1 + Math.round(at / step));
    setText($('reader-page'), pages > 1 ? 'Page ' + page + ' of ' + pages : '');
    var first = page <= 1, end = page >= pages;
    if ($('btn-page-up').disabled !== first) $('btn-page-up').disabled = first;
    if ($('btn-page-down').disabled !== end) $('btn-page-down').disabled = end;
  }
  // A swipe scrolls too: count the page once it settles, not on every
  // scroll event (each change redraws).
  var readerSettle = null;
  window.addEventListener('scroll', function () {
    if (current.view !== 'reader') return;
    if (readerSettle) clearTimeout(readerSettle);
    readerSettle = setTimeout(function () {
      readerSettle = null;
      readerPage();
      if (markup.on && markup.drawnAt !== window.pageYOffset) redrawInk();
    }, 250);
  });

  // While work runs in the open conversation, a small glance every few
  // seconds; when it ends, the conversation reloads once and shows the new
  // messages at the end. Nothing redraws while nothing changed (e-ink).
  var WATCH_MS = 6000;
  var FIRST_LOOK_MS = 4000;
  var watching = null;

  function watchConversation(id, expectWork, preserveScroll, justSent) {
    stopWatching();
    var sawWork = !!expectWork;
    var quietChecks = 0;
    var checking = false;
    // This watch's own token: a check that ends after another watch began
    // (or after watching stopped) changes nothing.
    var token = {};
    watchToken = token;
    workStatus(sawWork ? 'Working\u2026' : (justSent ? 'Sent \u00b7 waiting for it to start\u2026' : ''));
    var tick = async function () {
      if (checking || watchToken !== token) return;
      if (current.view !== 'convo' || !current.session || current.session.id !== id) { stopWatching(); return; }
      checking = true;
      try {
        var glance = (await (await ensureLink()).command({ type: 'get_glance' })).glance || {};
        if (watchToken !== token || current.view !== 'convo') return;
        applyGlance(glance);
        renderInlineApprovals();
        var tasks = (glance.running_tasks || []).filter(function (t) { return t.session_id === id; });
        var waiting = (glance.pending_approvals || []).some(function (a) { return a.session_id === id; });
        if (waiting) { sawWork = true; quietChecks = 0; workStatus('Waiting for your OK (above)'); return; }
        if (tasks.length) {
          sawWork = true;
          quietChecks = 0;
          workStatus('Working \u00b7 ' + (tasks[0].description || 'AIDaemon') + ' \u00b7 ' + since(tasks[0].started_at_ms));
          return;
        }
        // aidaemon's own turn is over (handing work to a coding agent ends it
        // at once): look at the conversation now, redrawn only if something
        // changed, and keep watching while an agent runs. Just after sending,
        // give the daemon a few checks to start before stopping.
        current.toEnd = !preserveScroll;
        var agentsRunning = await loadHistory();
        if (watchToken !== token) return;
        if (agentsRunning) {
          sawWork = true;
          quietChecks = 0;
          var run = runningRun();
          workStatus(run ? (run.agent || 'Agent') + ' working' + (run.step ? ' \u00b7 ' + run.step : '') +
            ' \u00b7 ' + since(run.started_at_ms) : 'Working\u2026');
          return;
        }
        if (!sawWork && ++quietChecks < 4) return;
        // Its answer is on screen now: "Sent…, the reply appears here" is done.
        if (sawWork) setText($('convo-note'), '');
        stopWatching();
      } catch (e) {
        if (watchToken === token) stopWatching();
      } finally {
        checking = false;
      }
    };
    watching = setInterval(tick, WATCH_MS);
    firstLook = setTimeout(tick, FIRST_LOOK_MS);
  }
  var firstLook = null;
  var watchToken = null;

  // A waiting approval for the open conversation shows on top of the
  // message box, so it is never missed while reading the conversation.
  var inlineSig = '';
  function renderInlineApprovals() {
    var box = $('convo-approvals');
    var id = current.session && current.session.id;
    var mine = (overview.pending_approvals || []).filter(function (a) { return a.session_id === id; });
    var canApprove = hasScope('approve');
    var sig = (canApprove ? '1:' : '0:') + mine.map(function (a) { return a.id; }).join(',');
    if (sig === inlineSig && box.childNodes.length === (mine.length ? mine.length : 0)) return;
    inlineSig = sig;
    clear(box);
    mine.forEach(function (a) {
      var card = el('div', 'inline-approval');
      card.appendChild(el('div', 'msg-from', 'Needs your OK · ' + riskWord(a.risk)));
      var text = el('div', 'msg-text');
      richText(text, preview(a.detail || a.summary).text);
      card.appendChild(text);
      var actions = el('div', 'actions');
      var review = el('button', 'btn btn-strong btn-small', 'Review \u25b8');
      review.type = 'button';
      review.addEventListener('click', function () { current.approvalFrom = 'convo'; openApproval(a); });
      actions.appendChild(review);
      if (canApprove) {
        var deny = el('button', 'btn btn-small', 'Deny');
        deny.type = 'button';
        deny.addEventListener('click', function () {
          current.approval = a;
          current.approvalFrom = 'convo';
          resolve('deny', deny);
        });
        actions.appendChild(deny);
      }
      card.appendChild(actions);
      box.appendChild(card);
    });
  }

  // The status line over the message box: what the work is doing and for
  // how long, refreshed at each check; empty when nothing runs. Set only
  // when it changes (each change redraws on e-ink).
  function workStatus(text) { setText($('convo-status'), text ? '\u25cf ' + drawable(text).slice(0, 160) : ''); }

  function since(ms) {
    var s = Math.max(0, Math.round((Date.now() - (ms || Date.now())) / 1000));
    if (s < 60) return s + 's';
    var m = Math.floor(s / 60);
    if (m < 60) return m + 'm ' + (s % 60) + 's';
    return Math.floor(m / 60) + 'h ' + (m % 60) + 'm';
  }

  // The latest-started run still running in the open conversation.
  function runningRun() {
    var best = null;
    Object.keys(current.historyRuns || {}).forEach(function (k) {
      var r = current.historyRuns[k];
      if (r.phase === 'running' && (!best || (r.started_at_ms || 0) > (best.started_at_ms || 0))) best = r;
    });
    return best;
  }

  function stopWatching() {
    workStatus('');
    if (firstLook) { clearTimeout(firstLook); firstLook = null; }
    if (watching) { clearInterval(watching); watching = null; }
    watchToken = null;
  }

  async function loadHistory() {
    var mine = ++loads.history;
    var box = $('convo-messages');
    if (!current.session || !current.session.id) { clear(box); return; }
    var id = current.session.id;
    var l = await ensureLink();
    var result = await l.command({ type: 'get_history', session_id: id, limit: current.historyLimit || 8 });
    if (mine !== loads.history || current.view !== 'convo' || !current.session || current.session.id !== id) return;
    var running = (result.runs || []).some(function (r) { return r.phase === 'running'; });
    current.historyRuns = {};
    (result.runs || []).forEach(function (r) { current.historyRuns[r.id] = r; });
    // Same messages and runs as on screen: leave the page alone (e-ink).
    var sig = (result.messages || []).map(function (m) { return m.id; }).join(',') + '|' +
      (result.runs || []).map(function (r) { return r.id + ':' + r.phase; }).join(',') + '|' + (current.historyLimit || 8);
    if (sig === current.historySig && current.historySession === current.session.id) {
      current.toEnd = false;
      return running;
    }
    current.historySig = sig;
    current.historySession = current.session.id;
    clear(box);
    blobUrls.forEach(function (u) { URL.revokeObjectURL(u); });
    blobUrls = [];
    var images = [];
    // A coding agent's answer lives on its run, not in a message: put each
    // ended run in time order among the messages, its answer a tap away.
    var items = (result.messages || []).map(function (m) { return { at: m.at_ms || 0, message: m }; });
    // Only the runs within the messages shown (the history lists them all).
    var oldest = items.length ? items[0].at : 0;
    (result.runs || []).forEach(function (r) {
      var at = r.ended_at_ms || r.started_at_ms || 0;
      if (!result.more || at >= oldest) items.push({ at: at, run: r });
    });
    items.sort(function (a, b) { return a.at - b.at; });
    // Older messages are fetched only when asked for.
    if (result.more) {
      var earlier = el('button', 'btn', 'Show earlier');
      earlier.type = 'button';
      earlier.addEventListener('click', function () {
        current.historyLimit = (current.historyLimit || 8) + 10;
        loadHistory();
      });
      box.appendChild(earlier);
    }
    items.forEach(function (item) {
      if (item.run) {
        var r = item.run;
        var card = el('div', 'msg');
        card.appendChild(el('div', 'msg-from', (r.agent || 'Agent') + ' · ' + (PHASE_WORD[r.phase] || r.phase) +
          (r.took ? ' · ' + r.took : '')));
        // A run's result is { text, report, mismatches }: its answer is text.
        var said = r.result && typeof r.result.text === 'string' ? r.result.text : '';
        messageBody(card, said || (r.phase === 'running' ? 'Working…' : 'No answer recorded.'), r.agent || 'Agent',
          said && r.session_id ? { view: 'convo', session_id: current.session.id, in_run: r.thread || r.id } : null);
        var steps = el('button', 'btn btn-small', 'Steps \u25b8');
        steps.type = 'button';
        steps.addEventListener('click', function () { openRun(r); });
        card.appendChild(steps);
        // Reply goes to this agent's own session (RunSummary.thread, or the
        // run itself when it started the thread), as in the app.
        if (r.session_id && hasScope('chat')) {
          var reply = el('button', 'btn btn-small', 'Reply');
          reply.type = 'button';
          reply.addEventListener('click', function () { replyTo(r); });
          card.appendChild(reply);
        }
        box.appendChild(card);
        return;
      }
      var m = item.message;
      var d = el('div', m.role === 'user' ? 'msg msg-you' : 'msg');
      d.appendChild(el('div', 'msg-from', m.role === 'user' ? 'You' : 'AIDaemon'));
      messageBody(d, m.text, m.role === 'user' ? 'You' : 'AIDaemon',
        m.role === 'user' || !m.text ? null : { view: 'convo', session_id: current.session.id });
      (m.attachments || []).forEach(function (a) {
        if (!a.url || !/^image\//.test(a.mime || '')) {
          d.appendChild(el('div', 'meta', 'File: ' + a.name));
          return;
        }
        var img = document.createElement('img');
        img.className = 'msg-image';
        img.alt = a.name;
        d.appendChild(img);
        images.push({ img: img, url: a.url, id: a.id });
      });
      box.appendChild(d);
    });
    loadImages(images, mine);
    if (current.toEnd) {
      current.toEnd = false;
      window.scrollTo(0, document.body.scrollHeight);
    }
    // An agent still running here: watch for its answer.
    if (running && !watching) watchConversation(current.session.id, true);
    return running;
  }

  // ---------------------------------------------------------- writing strip
  // Handwriting goes as pictures the model reads. Lines are written on a
  // short strip with "fast ink" (pure black squares, no smoothing: what the
  // Scribe redraws fastest), kept as canvases, and combined at send time
  // into a few sheets within the daemon's upload limits.
  var LINES_PER_SHEET = 8;
  var MAX_SHEETS = 4;
  var writing = { mode: 'type', lines: [], inked: false, drawing: false, last: null };

  function strip() { return $('strip'); }
  function stripCtx() { return inkContext(strip()); }

  // A drawing surface for the pen. Opaque and "desynchronized": Chrome may
  // then draw it straight to the screen (front buffer) instead of waiting
  // for the next composited frame, the browser's lowest-latency ink. Both
  // ink canvases are opaque (white paper, or the page drawn onto it), which
  // that path needs. The options count only on the first call per canvas.
  function inkContext(c) {
    if (!c.inkCtx) {
      var ctx = null;
      try { ctx = c.getContext('2d', { alpha: false, desynchronized: true }); } catch (e) { ctx = null; }
      c.inkCtx = ctx || c.getContext('2d');
    }
    return c.inkCtx;
  }
  function lowLatency(c) {
    var ctx = inkContext(c);
    var a = typeof ctx.getContextAttributes === 'function' ? ctx.getContextAttributes() : null;
    return !!(a && a.desynchronized);
  }

  function sizeStrip() {
    var c = strip();
    if (!c.clientWidth) return;
    if (c.width === c.clientWidth && c.height === c.clientHeight) return;
    c.width = c.clientWidth;
    c.height = c.clientHeight;
    clearStrip();
  }

  function clearStrip() {
    var ctx = stripCtx();
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, strip().width, strip().height);
    writing.inked = false;
  }

  function plot(a, b) {
    plotOn(stripCtx(), a, b);
    writing.inked = true;
  }

  // Fast ink from a to b: 3x3 black squares along the line.
  function plotOn(ctx, a, b) {
    ctx.fillStyle = '#000';
    var dx = b.x - a.x, dy = b.y - a.y;
    var n = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy))));
    for (var i = 0; i <= n; i++) {
      ctx.fillRect(Math.round(a.x + dx * i / n) - 1, Math.round(a.y + dy * i / n) - 1, 3, 3);
    }
  }

  function stripPoint(x, y) {
    var r = strip().getBoundingClientRect();
    return { x: x - r.left, y: y - r.top };
  }

  // The Kindle's browser reports the pen and a hand alike: every contact a
  // "touch" of 50x50 at pressure 0.5, no tilt. What tells them apart is how
  // they move: the pen moves at once, a resting hand stays put. So a touch
  // draws only once it has moved PEN_MOVE_PX within PEN_START_MS of landing
  // (its first samples are then drawn from where it landed); the first to
  // do so is the stroke, and the others are ignored until it lifts. A touch
  // that lifts within TAP_MS without moving is a dot (the pen's i and full
  // stop). One that rests longer is a hand and never draws. A contact the
  // browser calls a pen draws at once. And while the strip is out, two
  // touches at once never become a page scroll or zoom.
  var PEN_MOVE_PX = 6;
  var PEN_START_MS = 300;
  var TAP_MS = 200;
  var TOGETHER_MS = 50;
  // Smoothing: the share of the way to each new sample at rest, and how
  // much more per px/ms of pen speed (1 px/ms and faster: no smoothing).
  var SMOOTH_MIN = 0.35;
  var SMOOTH_PER_SPEED = 0.65;
  var strokePointer = null;

  function writingOpen() {
    return writing.mode === 'write' && $('write-box').className !== 'hidden';
  }

  // Pen input on a canvas: start(x, y) when a stroke begins (a palm's
  // stroke restarts when the pen takes over), move(x, y) for each sample,
  // end() when it lifts. Coordinates are the page's client coordinates.
  // predict(points), if given, gets where the browser expects the pen to be
  // next ([x, y, ...], maybe empty) after each batch of real samples.
  function attachPen(c, start, move, end, predict) {
    // Touches that may yet be the pen, by pointer id: where they landed and
    // their samples since ([x, y, t, ...]).
    var waiting = {};
    var strokeStats = null;
    // Light smoothing: the Kindle reports the pen like a finger, its
    // positions a little rough. Each drawn point moves part of the way to
    // the new sample: little when the pen is slow (where the roughness
    // shows), nearly all when it is fast (no lag on quick strokes). The
    // stroke still ends exactly where the pen lifted.
    var sm = null;
    function smoothMove(x, y, t) {
      if (!sm) { sm = { x: x, y: y, t: t, rx: x, ry: y }; move(x, y, t); return; }
      var dt = Math.max(1, t - sm.t);
      var speed = Math.sqrt((x - sm.rx) * (x - sm.rx) + (y - sm.ry) * (y - sm.ry)) / dt;
      var a = Math.min(1, SMOOTH_MIN + speed * SMOOTH_PER_SPEED);
      sm.x += (x - sm.x) * a;
      sm.y += (y - sm.y) * a;
      sm.t = t; sm.rx = x; sm.ry = y;
      move(sm.x, sm.y, t);
    }
    // The pen's eraser end, where the browser tells it apart: a pen whose
    // eraser button (32) is down, or button 5.
    function isEraser(e) {
      return e.pointerType === 'pen' && ((e.buttons & 32) === 32 || e.button === 5);
    }
    function begin(id, pts, eraser) {
      var others = Object.keys(waiting).filter(function (k) { return +k !== id; });
      logInk('pen id=' + id + ' after ' + (pts.length / 3) + ' samples' +
        (others.length ? ', dropping waiting ' + others.join(',') : ''));
      strokeStats = { id: id, at: performance.now(), samples: penSamples, events: penEvents, held: penHeld };
      waiting = {};
      strokePointer = id;
      penDown = true;
      start(pts[0], pts[1], !!eraser);
      sm = { x: pts[0], y: pts[1], t: pts[2], rx: pts[0], ry: pts[1] };
      for (var i = 3; i < pts.length; i += 3) smoothMove(pts[i], pts[i + 1], pts[i + 2]);
    }
    c.addEventListener('pointerdown', function (e) {
      e.preventDefault();
      noteContact(e);
      logInk('down id=' + e.pointerId + ' ' + (e.pointerType || '?') + ' ' + Math.round(e.width || 0) + 'x' +
        Math.round(e.height || 0) + ' p' + e.pressure + ' b' + e.button + '/' + e.buttons +
        (isEraser(e) ? ' ERASER' : '') + ' at ' + Math.round(e.clientX) + ',' + Math.round(e.clientY) +
        (strokePointer !== null ? ' (stroke ' + strokePointer + ' going: ignored)' : ''));
      try { c.setPointerCapture(e.pointerId); } catch (err) { /* old browser */ }
      if (strokePointer !== null) return;
      // Two touches landing together are a hand, not the pen: neither draws.
      var together = Object.keys(waiting).filter(function (k) { return e.timeStamp - waiting[k].at < TOGETHER_MS; });
      if (together.length) {
        logInk('hand: id=' + e.pointerId + ' landed with ' + together.join(',') + '; neither draws');
        together.forEach(function (k) { delete waiting[k]; });
        return;
      }
      if (e.pointerType === 'pen') { begin(e.pointerId, [e.clientX, e.clientY, e.timeStamp], isEraser(e)); return; }
      waiting[e.pointerId] = { at: e.timeStamp, pts: [e.clientX, e.clientY, e.timeStamp], eraser: isEraser(e) };
    });
    // pointerrawupdate comes as each pen sample arrives; pointermove waits
    // for the next frame (and batches the samples since). Ink drawn on the
    // raw event shows a frame sooner.
    // Both are listened to: a browser that has the raw event but never
    // sends it for this pen still draws from pointermove.
    var rawSeen = false;
    function sample(e) {
      if (e.type === 'pointerrawupdate') { rawSeen = true; penRaw = true; }
      else if (rawSeen) return;
      // A batched event carries every sample since the last; take them all.
      var list = typeof e.getCoalescedEvents === 'function' ? e.getCoalescedEvents() : [];
      if (!list || !list.length) list = [e];
      var w = waiting[e.pointerId];
      if (w && strokePointer === null) {
        for (var k = 0; k < list.length; k++) {
          var t = list[k].timeStamp || e.timeStamp;
          if (t - w.at > PEN_START_MS) {
            logInk('rest id=' + e.pointerId + ': no ' + PEN_MOVE_PX + ' px move in ' + PEN_START_MS + ' ms, a hand');
            delete waiting[e.pointerId];
            return;
          }
          w.pts.push(list[k].clientX, list[k].clientY, t);
          if (Math.abs(list[k].clientX - w.pts[0]) > PEN_MOVE_PX || Math.abs(list[k].clientY - w.pts[1]) > PEN_MOVE_PX) {
            begin(e.pointerId, w.pts, w.eraser);
            break;
          }
        }
        return;
      }
      if (!penDown || e.pointerId !== strokePointer) return;
      for (var i = 0; i < list.length; i++) smoothMove(list[i].clientX, list[i].clientY, list[i].timeStamp || e.timeStamp);
      penSamples += list.length;
      penEvents++;
      // How long the browser held this sample before the page got it.
      var held = performance.now() - e.timeStamp;
      if (held >= 0 && held < 1000) penHeld += held;
      if (predict) {
        var ahead = [];
        var guess = typeof e.getPredictedEvents === 'function' ? e.getPredictedEvents() : [];
        for (var j = 0; guess && j < guess.length; j++) ahead.push(guess[j].clientX, guess[j].clientY);
        predict(ahead);
      }
    }
    // Listened to even where the browser does not say it has it.
    c.addEventListener('pointerrawupdate', sample);
    c.addEventListener('pointermove', sample);
    function up(e) {
      var w = waiting[e.pointerId];
      if (w) {
        delete waiting[e.pointerId];
        // A quick tap that never moved: a dot.
        if (e.type === 'pointerup' && strokePointer === null && e.timeStamp - w.at < TAP_MS) {
          logInk('dot id=' + e.pointerId + ' (tap ' + Math.round(e.timeStamp - w.at) + ' ms)');
          begin(e.pointerId, w.pts.slice(0, 3), w.eraser);
        } else {
          logInk(e.type + ' id=' + e.pointerId + ' after ' + Math.round(e.timeStamp - w.at) + ' ms: never drew');
          flushInkLogSoon();
          return;
        }
      }
      if (e.pointerId !== strokePointer) {
        logInk(e.type + ' id=' + e.pointerId + ' (not the stroke)');
        flushInkLogSoon();
        return;
      }
      strokePointer = null;
      // Close the smoothed line onto where the pen really lifted.
      if (sm && e.type === 'pointerup' && (sm.x !== sm.rx || sm.y !== sm.ry)) move(sm.rx, sm.ry, e.timeStamp);
      sm = null;
      penDown = false;
      // The Kindle cancels a touch it judges a palm, 50-170 ms after it
      // lands: by then a hand that moved may have begun a stroke. It goes.
      end(e.type === 'pointercancel');
      if (strokeStats && strokeStats.id === e.pointerId) {
        var ms = Math.max(1, performance.now() - strokeStats.at);
        var ev = Math.max(1, penEvents - strokeStats.events);
        logInk(e.type + ' id=' + e.pointerId + ' stroke ' + Math.round(ms) + ' ms, ' + (penSamples - strokeStats.samples) +
          ' samples, ' + (penEvents - strokeStats.events) + ' updates (' + Math.round(ev * 1000 / ms) + '/s), held ' +
          Math.round((penHeld - strokeStats.held) / ev) + ' ms, predict ' + inkPredict);
      }
      flushInkLogSoon();
    }
    c.addEventListener('pointerup', up);
    c.addEventListener('pointercancel', up);
    c.addEventListener('touchstart', function (e) { e.preventDefault(); }, { passive: false });
    c.addEventListener('touchmove', function (e) { e.preventDefault(); }, { passive: false });
  }
  var penDown = false;

  // Pen debugging lines, sent to the daemon's log (client_log, protocol
  // 1.66) once the pen has rested, never while it draws. A daemon without
  // client_log refuses them; they are then dropped.
  // Debugging the pen: opened as .../?debug, the page sends these lines
  // and shows the ink check under the page; otherwise neither.
  var INK_DEBUG = /[?&]debug(=|&|$)/.test(window.location.search);
  var inkLog = [];
  var inkLogDropped = 0;
  var inkLogTimer = null;
  function logInk(line) {
    if (!INK_DEBUG) return;
    if (inkLog.length >= 400) { inkLogDropped++; return; }
    inkLog.push(Math.round(performance.now()) + ' ' + line);
  }
  function flushInkLogSoon() {
    if (inkLogTimer) clearTimeout(inkLogTimer);
    inkLogTimer = setTimeout(flushInkLog, 1500);
  }
  async function flushInkLog() {
    inkLogTimer = null;
    if (penDown || !inkLog.length) return;
    var lines = inkLog.splice(0, 200);
    if (inkLogDropped) { lines.push('dropped ' + inkLogDropped + ' lines'); inkLogDropped = 0; }
    try {
      await (await ensureLink()).command({ type: 'client_log', lines: lines });
    } catch (e) { return; }
    if (inkLog.length) flushInkLogSoon();
  }
  // The last few contacts as the browser describes them (kind, size,
  // pressure, tilt), for telling the pen from a hand on this device.
  var contacts = [];
  function noteContact(e) {
    contacts.push(String(e.pointerType || '?').charAt(0) + ' ' + Math.round(e.width || 0) + 'x' +
      Math.round(e.height || 0) + ' p' + (Math.round((e.pressure || 0) * 100) / 100) +
      ' t' + Math.round(e.tiltX || 0) + '/' + Math.round(e.tiltY || 0));
    if (contacts.length > 4) contacts.shift();
  }
  // For the ink check the mark-up bar shows: pen samples drawn, events
  // they came in (the screen updates ink can get), raw events seen.
  var penSamples = 0;
  var penEvents = 0;
  var penRaw = false;
  // Drawing ahead of the pen where the browser predicts it (on unless
  // switched off from the ink check; kept on this device).
  var penHeld = 0;
  // Ink drawn ahead of the pen: off; 'short', where the browser predicts
  // it (about one input update ahead); or the pen's recent motion carried
  // on 60, 90 or 120 ms, to cover part of the screen's own delay.
  // Switched from the ink check; kept on this device.
  var PREDICT_MODES = ['off', '60', '90', '120', 'short'];
  var inkPredict = 'off';
  try {
    var savedPredict = localStorage.getItem('aidaemon-eink-predict-2');
    if (PREDICT_MODES.indexOf(savedPredict) >= 0) inkPredict = savedPredict;
  } catch (e) { /* blocked */ }
  function leadMs() { return /^\d+$/.test(inkPredict) ? +inkPredict : 0; }

  function setupStrip() {
    var before = null;
    attachPen(strip(), function (x, y) {
      sizeStrip();
      // The strip as it was, to put back if the Kindle cancels the stroke.
      try { before = { image: stripCtx().getImageData(0, 0, strip().width, strip().height), inked: writing.inked }; }
      catch (e) { before = null; }
      writing.drawing = true;
      writing.last = stripPoint(x, y);
    }, function (x, y) {
      if (!writing.drawing) return;
      var p = stripPoint(x, y);
      plot(writing.last, p);
      writing.last = p;
    }, function (cancelled) {
      writing.drawing = false;
      writing.last = null;
      if (cancelled && before) {
        stripCtx().putImageData(before.image, 0, 0);
        writing.inked = before.inked;
        logInk('cancelled stroke erased (strip)');
      }
      before = null;
    });
    // Page-wide: while writing or marking up, a resting palm plus the pen
    // must not scroll or zoom the page (one finger alone still scrolls).
    function guard(e) {
      if (!writingOpen() && !markup.on) return;
      if (penDown || (e.touches && e.touches.length > 1)) e.preventDefault();
    }
    document.addEventListener('touchstart', guard, { passive: false });
    document.addEventListener('touchmove', guard, { passive: false });
  }

  function renderWriteLines() {
    var box = $('write-lines');
    clear(box);
    var count = writing.lines.length;
    $('btn-undo-line').disabled = !count;
    if (!count) return;
    box.appendChild(el('div', null, count + (count === 1 ? ' line kept' : ' lines kept')));
    var last = writing.lines[count - 1];
    var previewCanvas = document.createElement('canvas');
    previewCanvas.className = 'lines-preview';
    previewCanvas.width = last.width;
    previewCanvas.height = last.height;
    previewCanvas.getContext('2d').drawImage(last, 0, 0);
    box.appendChild(previewCanvas);
  }

  function keepLine() {
    if (!writing.inked) return true;
    if (writing.lines.length >= LINES_PER_SHEET * MAX_SHEETS) {
      $(writing.form === 'newcode' ? 'newcode-note' : 'convo-note').textContent =
        'That is as many lines as one message takes. Send it, then write more.';
      return false;
    }
    var copy = document.createElement('canvas');
    copy.width = strip().width;
    copy.height = strip().height;
    copy.getContext('2d').drawImage(strip(), 0, 0);
    writing.lines.push(copy);
    renderWriteLines();
    clearStrip();
    return true;
  }

  function undoLine() {
    if (!writing.lines.length) return;
    writing.lines.pop();
    renderWriteLines();
  }

  function clearAllLines() {
    writing.lines = [];
    renderWriteLines();
    clearStrip();
  }

  // One writing strip, moved into whichever form is open: a conversation's
  // message box, or a new coding session.
  var FORMS = {
    convo: { slot: 'convo-write-slot', text: 'convo-text', type: 'mode-type', write: 'mode-write' },
    newcode: { slot: 'newcode-write-slot', text: 'newcode-text', type: 'nc-mode-type', write: 'nc-mode-write' }
  };
  writing.form = 'convo';

  function setMode(mode, form) {
    form = form || writing.form;
    if (form !== writing.form) clearAllLines();
    writing.form = form;
    writing.mode = mode;
    var f = FORMS[form];
    $(f.slot).appendChild($('write-box'));
    var blocked = form === 'convo' && !hasScope('chat');
    // One input at a time: the strip, or the text box (hidden when view-only).
    $('write-box').className = !blocked && mode === 'write' ? '' : 'hidden';
    $(f.text).className = !blocked && mode === 'type' ? '' : 'hidden';
    $(f.type).className = mode === 'type' ? 'btn mode active' : 'btn mode';
    $(f.write).className = mode === 'write' ? 'btn mode active' : 'btn mode';
    if (!blocked && mode === 'write') { writing.inked = false; strip().width = 0; sizeStrip(); }
  }

  // The written lines, uploaded as PNG sheets: their attachments.
  async function uploadHandwriting(l, noteEl) {
    noteEl.textContent = 'Sending your handwriting…';
    var pngs = await sheets();
    var attachments = [];
    for (var i = 0; i < pngs.length; i++) {
      var up = await l.command({
        type: 'upload_file', name: 'handwriting-' + (i + 1) + '.png', mime: 'image/png', data: pngs[i]
      });
      keepLocalPicture(up.attachment && up.attachment.id, pngs[i]);
      attachments.push(up.attachment);
    }
    return attachments;
  }

  // The kept lines as PNG sheets (base64), at most MAX_SHEETS.
  async function sheets() {
    var out = [];
    for (var i = 0; i < writing.lines.length; i += LINES_PER_SHEET) {
      var group = writing.lines.slice(i, i + LINES_PER_SHEET);
      var sheet = document.createElement('canvas');
      sheet.width = group[0].width;
      sheet.height = group.reduce(function (h, c) { return h + c.height; }, 0);
      var ctx = sheet.getContext('2d');
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, sheet.width, sheet.height);
      var y = 0;
      group.forEach(function (c) { ctx.drawImage(c, 0, y); y += c.height; });
      out.push(sheet.toDataURL('image/png').split(',')[1]);
    }
    return out;
  }

  // ---------------------------------------------------------------- mark up
  // Pen marks over an answer in the reader: circles, underlines, notes in
  // the margin. While marking, the screen is one opaque canvas: the page's
  // words drawn where the page laid them out, then the ink. Ink then goes
  // straight onto that canvas (fast ink, on the low-latency path when the
  // browser has it) with no page layer under it to composite. At Send each
  // marked screen is drawn the same way into a picture.
  // Strokes are kept in page coordinates, with the screen they were drawn
  // on, so paging while marking keeps each mark on its words.
  var MAX_MARK_SHEETS = 4;
  var markup = { on: false, strokes: [], live: null, drawnAt: 0, screen: null, checked: false };

  function inkCanvas() { return $('markup-ink'); }

  function setupMarkup() {
    attachPen(inkCanvas(), function (x, y, eraserEnd) {
      var top = window.pageYOffset;
      if (markup.noteLater) { clearTimeout(markup.noteLater); markup.noteLater = null; }
      if (markup.erasing || eraserEnd) {
        // An eraser stroke: no ink; marks it touches go as it passes.
        markup.live = { erase: true, erased: [], last: { x: x, y: y + top } };
        eraseAt(x, y + top);
        return;
      }
      markup.live = { top: top, pts: [x, y + top], minX: x, maxX: x, minY: y + top, maxY: y + top,
        at: Date.now(), samples: penSamples, events: penEvents, held: penHeld, recent: [] };
      inkLine({ x: x, y: y }, { x: x, y: y });
    }, function (x, y, t) {
      var s = markup.live;
      if (!s) return;
      if (s.erase) { eraseAlong(s, x, y + window.pageYOffset); return; }
      var n = s.pts.length;
      var top = window.pageYOffset;
      // Real ink goes over the guess; the guess is replaced only every
      // PREDICT_EVERY_MS (erasing and redrawing it at each update cost the
      // Kindle a third of its updates).
      // The last ~50 ms of samples, for the long prediction's speed.
      s.recent.push(x, y, t);
      while (s.recent.length > 3 && t - s.recent[2] > 50) s.recent.splice(0, 3);
      inkLine({ x: s.pts[n - 2], y: s.pts[n - 1] - top }, { x: x, y: y });
      s.pts.push(x, y + top);
      if (x < s.minX) s.minX = x;
      if (x > s.maxX) s.maxX = x;
      if (y + top < s.minY) s.minY = y + top;
      if (y + top > s.maxY) s.maxY = y + top;
    }, function (cancelled) {
      var s = markup.live;
      markup.live = null;
      unpredict();
      if (!s) return;
      if (s.erase) {
        if (!s.erased.length) return;
        if (cancelled) {
          // A hand the Kindle cancelled: what it erased comes back.
          s.erased.forEach(function (gone) { markup.strokes.splice(gone.at, 0, gone.stroke); });
          logInk('cancelled eraser: ' + s.erased.length + ' marks restored');
          redrawInk();
          return;
        }
        markup.history.push({ erased: s.erased });
        return;
      }
      if (cancelled) {
        // Its ink is on the screen and on the copy: draw the screen again
        // without it.
        logInk('cancelled stroke erased (mark up)');
        var top = window.pageYOffset;
        redrawInk({ x: s.minX - 4, y: s.minY - top - 4, w: s.maxX - s.minX + 8, h: s.maxY - s.minY + 8 });
        return;
      }
      markup.strokes.push(s);
      markup.history.push({ added: s });
      // After each real stroke: how the ink path ran in it (stroke count
      // included, to see whether it slows the longer the page is used).
      var ms = Date.now() - s.at;
      if (!INK_DEBUG) {
        // The hint under the page goes once the first mark is down.
        // (Until it has gone: a stroke begun within the wait puts it off.)
        if (!markup.checked) noteWhenIdle(function () { markup.checked = true; markNote(''); });
      } else if (ms > 300) {
        markup.checked = true;
        inkStrokes++;
        var events = Math.max(1, penEvents - s.events);
        markup.check = 'Ink #' + inkStrokes + ': ' + Math.round((penSamples - s.samples) * 1000 / ms) + ' samples/s \u00b7 ' +
          Math.round(events * 1000 / ms) + ' updates/s \u00b7 held ' + Math.round((penHeld - s.held) / events) +
          ' ms \u00b7 raw ' + (penRaw ? 'on' : 'off') +
          ' \u00b7 low-latency ' + (lowLatency(inkCanvas()) ? 'on' : 'off');
        noteWhenIdle(showInkCheck);
      } else if (!markup.checked) {
        noteWhenIdle(function () { markNote(''); });
      }
    }, function (ahead) {
      if (inkPredict === 'off' || !markup.live) return;
      var now = performance.now();
      if (markup.predicted && now - markup.predictedAt < PREDICT_EVERY_MS) return;
      unpredict();
      markup.predictedAt = now;
      if (leadMs()) ahead = carryOn(markup.live.recent, leadMs());
      if (!ahead.length) return;
      // From the last real sample along the predicted points, no further
      // than a short reach (a wrong guess is erased at the next sample).
      var p = markup.live.pts;
      var top = window.pageYOffset;
      var from = { x: p[p.length - 2], y: p[p.length - 1] - top };
      var o = { x: from.x, y: from.y };
      var r = { x0: from.x, y0: from.y, x1: from.x, y1: from.y };
      var ctx = inkContext(inkCanvas());
      for (var i = 0; i < ahead.length; i += 2) {
        var to = { x: ahead[i], y: ahead[i + 1] };
        var reach = leadMs() ? leadMs() + 10 : PREDICT_REACH;
        if (Math.abs(to.x - o.x) > reach || Math.abs(to.y - o.y) > reach) break;
        plotOn(ctx, from, to);
        r.x0 = Math.min(r.x0, to.x); r.y0 = Math.min(r.y0, to.y);
        r.x1 = Math.max(r.x1, to.x); r.y1 = Math.max(r.y1, to.y);
        from = to;
      }
      if (from.x !== o.x || from.y !== o.y) markup.predicted = r;
    });
    $('markup-note').addEventListener('click', function () {
      if (!INK_DEBUG || !markup.check) return;
      inkPredict = PREDICT_MODES[(PREDICT_MODES.indexOf(inkPredict) + 1) % PREDICT_MODES.length];
      try { localStorage.setItem('aidaemon-eink-predict-2', inkPredict); } catch (e) { /* blocked */ }
      // The numbers were measured with the old setting: the next stroke
      // measures again.
      markup.checked = false;
      markup.check = 'Ink: measuring with the next stroke';
      showInkCheck();
    });
    $('btn-markup').addEventListener('click', startMarkup);
    $('btn-markup-cancel').addEventListener('click', stopMarkup);
    // Undo steps back through what was drawn, erased and cleared.
    $('btn-markup-undo').addEventListener('click', function () {
      var last = markup.history.pop();
      if (!last) return;
      if (last.added) {
        var i = markup.strokes.lastIndexOf(last.added);
        if (i >= 0) markup.strokes.splice(i, 1);
      } else if (last.erased) {
        // Put back in the order they were taken out.
        for (var k = last.erased.length - 1; k >= 0; k--) {
          markup.strokes.splice(last.erased[k].at, 0, last.erased[k].stroke);
        }
      } else if (last.cleared) {
        markup.strokes = last.cleared;
      }
      redrawInk();
    });
    $('btn-markup-clear').addEventListener('click', function () {
      if (!markup.strokes.length) return;
      markup.history.push({ cleared: markup.strokes });
      markup.strokes = [];
      redrawInk();
    });
    $('btn-markup-eraser').addEventListener('click', function () {
      markup.erasing = !markup.erasing;
      $('btn-markup-eraser').className = markup.erasing ? 'btn btn-strong' : 'btn';
      setText($('btn-markup-eraser'), markup.erasing ? 'Eraser on' : 'Eraser');
    });
    $('btn-markup-send').addEventListener('click', sendMarks);
    window.addEventListener('resize', function () { if (markup.on) { sizeInk(); redrawInk(); } });
  }

  function markNote(text) { setText($('markup-note'), text); }

  // The eraser: a mark goes whole when the eraser passes within
  // ERASE_PX of any of its points (page coordinates).
  var ERASE_PX = 14;
  function eraseAt(x, y) {
    var s = markup.live;
    for (var i = markup.strokes.length - 1; i >= 0; i--) {
      var m = markup.strokes[i];
      if (x < m.minX - ERASE_PX || x > m.maxX + ERASE_PX || y < m.minY - ERASE_PX || y > m.maxY + ERASE_PX) continue;
      var p = m.pts;
      for (var k = 0; k < p.length; k += 2) {
        if (Math.abs(p[k] - x) <= ERASE_PX && Math.abs(p[k + 1] - y) <= ERASE_PX) {
          markup.strokes.splice(i, 1);
          s.erased.push({ at: i, stroke: m });
          var top = window.pageYOffset;
          redrawInk({ x: m.minX - 4, y: m.minY - top - 4, w: m.maxX - m.minX + 8, h: m.maxY - m.minY + 8 });
          break;
        }
      }
    }
  }
  // Along the eraser's path, a few pixels at a time, so a quick swipe
  // misses nothing between two samples.
  function eraseAlong(s, x, y) {
    var dx = x - s.last.x, dy = y - s.last.y;
    var n = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) / (ERASE_PX / 2)));
    for (var i = 1; i <= n; i++) eraseAt(s.last.x + dx * i / n, s.last.y + dy * i / n);
    s.last = { x: x, y: y };
  }

  // Text below the page changes only once the pen has rested: on the
  // Kindle a repaint outside the ink holds back pen input while it runs,
  // so a stroke started during it arrives in a few late batches.
  var NOTE_IDLE_MS = 1500;
  function noteWhenIdle(fn) {
    if (markup.noteLater) clearTimeout(markup.noteLater);
    markup.noteLater = setTimeout(function () {
      markup.noteLater = null;
      if (markup.on && !markup.live) { logInk('readout repaint'); fn(); }
    }, NOTE_IDLE_MS);
  }

  function showInkCheck() {
    markNote(markup.check + ' \u00b7 touches: ' + contacts.join(' | ') + ' \u00b7 predict ' + (leadMs() ? inkPredict + ' ms' : inkPredict) + ' (tap to switch)');
  }

  // Real ink goes on the screen and on its copy (the copy has no predicted
  // ink, so a wrong guess is erased by putting the copy back over it).
  var PREDICT_REACH = 40;
  // Strokes measured since the page loaded.
  var inkStrokes = 0;
  var PREDICT_EVERY_MS = 30;

  // Where the pen will be `lead` ms from its last sample if it keeps its
  // speed and turn: velocity from the newest and oldest of the recent
  // samples, the turn from how that velocity changed across them (halved:
  // a turn guessed too sharp looks worse than one too wide). Points along
  // the way so a curve stays a curve. None when the pen is nearly still.
  // In a sharp turn (a letter's corner) the guess is shortened: the
  // further it reaches there, the more often it is wrong.
  function carryOn(r, lead) {
    var n = r.length / 3;
    if (n < 3) return [];
    var x2 = r[r.length - 3], y2 = r[r.length - 2], t2 = r[r.length - 1];
    var mid = Math.floor(n / 2) * 3;
    var x1 = r[mid], y1 = r[mid + 1], t1 = r[mid + 2];
    var x0 = r[0], y0 = r[1], t0 = r[2];
    var da = t1 - t0, db = t2 - t1;
    if (da < 4 || db < 4) return [];
    var vx = (x2 - x1) / db, vy = (y2 - y1) / db;
    if (Math.abs(vx) + Math.abs(vy) < 0.05) return [];
    var ux = (x1 - x0) / da, uy = (y1 - y0) / da;
    var ax = (vx - ux) / ((da + db) / 2) * 0.5;
    var ay = (vy - uy) / ((da + db) / 2) * 0.5;
    // How much the direction changed across the recent samples (1 straight,
    // 0 a right angle, below 0 doubling back).
    var nu = Math.sqrt(ux * ux + uy * uy), nv = Math.sqrt(vx * vx + vy * vy);
    var straight = nu > 0.02 ? (ux * vx + uy * vy) / (nu * nv) : 1;
    if (straight < 0) return [];
    if (straight < 0.9) lead = lead * Math.max(0.25, (straight - 0.2) / 0.7);
    var out = [];
    for (var k = 1; k <= 4; k++) {
      var dt = lead * k / 4;
      out.push(x2 + vx * dt + ax * dt * dt / 2, y2 + vy * dt + ay * dt * dt / 2);
    }
    return out;
  }
  function inkLine(a, b) {
    plotOn(inkContext(inkCanvas()), a, b);
    if (markup.base) plotOn(markup.base.getContext('2d'), a, b);
  }

  function unpredict() {
    var r = markup.predicted;
    if (!r) return;
    markup.predicted = null;
    var c = inkCanvas();
    var x = Math.max(0, Math.floor(r.x0) - 2), y = Math.max(0, Math.floor(r.y0) - 2);
    var w = Math.min(c.width, Math.ceil(r.x1) + 3) - x, h = Math.min(c.height, Math.ceil(r.y1) + 3) - y;
    if (w > 0 && h > 0 && markup.base) inkContext(c).drawImage(markup.base, x, y, w, h, x, y, w, h);
  }

  function startMarkup() {
    if (!current.readerTarget) return;
    markup.on = true;
    markup.strokes = [];
    markup.history = [];
    markup.erasing = false;
    $('btn-markup-eraser').className = 'btn';
    setText($('btn-markup-eraser'), 'Eraser');
    markup.live = null;
    markup.screen = null;
    markup.checked = false;
    markup.check = '';
    markup.predicted = null;
    $('view-reader').classList.add('marking');
    $('markup-bar').className = 'markup-bar';
    $('btn-markup').className = 'btn hidden';
    markNote('Write or circle on the page.');
    sizeInk();
    // Painted before it shows: an opaque canvas starts black.
    redrawInk();
    inkCanvas().className = '';
    readerPage();
  }

  function stopMarkup() {
    markup.on = false;
    markup.strokes = [];
    markup.live = null;
    $('view-reader').classList.remove('marking');
    $('markup-bar').className = 'markup-bar hidden';
    inkCanvas().className = 'hidden';
    $('btn-markup').className = current.readerTarget ? 'btn' : 'btn hidden';
    markNote('');
    if (current.view === 'reader') readerPage();
  }

  // The layer covers the screen down to the pager, one canvas pixel per
  // CSS pixel (what the strip does too: the least to redraw).
  function sizeInk() {
    var c = inkCanvas();
    var w = document.documentElement.clientWidth;
    var h = Math.max(100, Math.floor(Math.min(window.innerHeight, $('reader-pager').getBoundingClientRect().top)));
    if (c.width !== w) c.width = w;
    if (c.height !== h) c.height = h;
    if (!markup.base) markup.base = document.createElement('canvas');
    if (markup.base.width !== w) markup.base.width = w;
    if (markup.base.height !== h) markup.base.height = h;
  }

  // The screen shown now, words and marks (after paging, undo or clear).
  // A screen's words are measured once and kept while it stays.
  // `area` (screen pixels), if given: only that part of the screen is put
  // back (a smaller e-ink update).
  function redrawInk(area) {
    var c = inkCanvas();
    var ctx = inkContext(c);
    var top = window.pageYOffset;
    markup.drawnAt = top;
    if (!markup.screen || markup.screen.top !== top || markup.screen.height !== c.height || markup.screen.width !== c.width) {
      markup.screen = { top: top, height: c.height, width: c.width, words: wordsOn([top], c.height) };
    }
    var base = markup.base.getContext('2d');
    paintWords(base, markup.screen.words, top, c.width, c.height);
    markup.strokes.forEach(function (s) {
      if (s.maxY < top || s.minY > top + c.height) return;
      drawStroke(base, s, top);
    });
    markup.predicted = null;
    if (!area) { ctx.drawImage(markup.base, 0, 0); return; }
    var x = Math.max(0, Math.floor(area.x)), y = Math.max(0, Math.floor(area.y));
    var w = Math.min(c.width - x, Math.ceil(area.w)), h = Math.min(c.height - y, Math.ceil(area.h));
    if (w > 0 && h > 0) ctx.drawImage(markup.base, x, y, w, h, x, y, w, h);
  }

  // White paper and the words between `top` and `top + height` (page
  // coordinates), drawn `top` higher.
  function paintWords(ctx, words, top, width, height) {
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = '#000';
    ctx.textBaseline = 'middle';
    var font = null;
    words.forEach(function (w) {
      if (w.bottom < top || w.top > top + height) return;
      if (w.font !== font) { font = w.font; ctx.font = font; }
      ctx.fillText(w.text, w.left, (w.top + w.bottom) / 2 - top);
    });
  }

  function drawStroke(ctx, s, top) {
    var p = s.pts;
    var last = { x: p[0], y: p[1] - top };
    plotOn(ctx, last, last);
    for (var i = 2; i < p.length; i += 2) {
      var next = { x: p[i], y: p[i + 1] - top };
      plotOn(ctx, last, next);
      last = next;
    }
  }

  // The reader's words with where they sit on the page, for the screens
  // given (page tops, each `height` tall): only text near them is measured.
  function wordsOn(tops, height) {
    var body = $('reader-body');
    var scroll = window.pageYOffset;
    var range = document.createRange();
    var fonts = [];
    var words = [];
    function near(t, b) {
      for (var i = 0; i < tops.length; i++) if (b >= tops[i] && t <= tops[i] + height) return true;
      return false;
    }
    var walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT, null, false);
    var node;
    while ((node = walker.nextNode())) {
      range.selectNodeContents(node);
      var box = range.getBoundingClientRect();
      if (!near(box.top + scroll, box.bottom + scroll)) continue;
      var parent = node.parentNode;
      var font = null;
      for (var f = 0; f < fonts.length; f++) if (fonts[f].el === parent) font = fonts[f].font;
      if (!font) {
        var cs = window.getComputedStyle(parent);
        font = cs.fontStyle + ' ' + cs.fontWeight + ' ' + cs.fontSize + ' ' + cs.fontFamily;
        fonts.push({ el: parent, font: font });
      }
      var text = node.nodeValue;
      var re = /\S+/g;
      var m;
      while ((m = re.exec(text))) {
        range.setStart(node, m.index);
        range.setEnd(node, m.index + m[0].length);
        var rects = range.getClientRects();
        if (!rects.length) continue;
        var r = rects[0];
        words.push({
          text: m[0], font: font, left: r.left, right: r.right,
          top: r.top + scroll, bottom: r.bottom + scroll
        });
      }
    }
    return words;
  }

  // Each screen with marks as a PNG (base64), and the words the marks touch.
  function markSheets() {
    var c = inkCanvas();
    var height = c.height;
    var tops = [];
    markup.strokes.forEach(function (s) { if (tops.indexOf(s.top) < 0) tops.push(s.top); });
    tops.sort(function (a, b) { return a - b; });
    var words = wordsOn(tops, height);
    var pngs = tops.map(function (screen) {
      // Only the rows with words or marks (the screen's empty header and
      // foot would only make the picture bigger to send).
      var lo = Infinity, hi = -Infinity;
      words.forEach(function (w) {
        if (w.bottom < screen || w.top > screen + height) return;
        lo = Math.min(lo, w.top); hi = Math.max(hi, w.bottom);
      });
      markup.strokes.forEach(function (s) {
        if (s.top !== screen) return;
        lo = Math.min(lo, s.minY); hi = Math.max(hi, s.maxY);
      });
      var top = Math.max(screen, Math.floor(lo) - 16);
      var bottom = Math.min(screen + height, Math.ceil(hi) + 16);
      var sheet = document.createElement('canvas');
      sheet.width = c.width;
      sheet.height = Math.max(1, bottom - top);
      var ctx = sheet.getContext('2d');
      paintWords(ctx, words.filter(function (w) { return w.bottom >= screen && w.top <= screen + height; }),
        top, sheet.width, sheet.height);
      markup.strokes.forEach(function (s) { if (s.top === screen) drawStroke(ctx, s, top); });
      return sheet.toDataURL('image/png').split(',')[1];
    });
    // Words under or inside a mark's box, in reading order, runs joined.
    var PAD = 4;
    var runs = [];
    var run = [];
    words.forEach(function (w) {
      var hit = markup.strokes.some(function (s) {
        return w.right >= s.minX - PAD && w.left <= s.maxX + PAD && w.bottom >= s.minY - PAD && w.top <= s.maxY + PAD;
      });
      if (hit) run.push(w.text);
      else if (run.length) { runs.push(run.join(' ')); run = []; }
    });
    if (run.length) runs.push(run.join(' '));
    var marked = runs.join(' … ');
    if (marked.length > 600) marked = marked.slice(0, 600) + ' …';
    return { pngs: pngs, marked: marked };
  }

  async function sendMarks() {
    var target = current.readerTarget;
    if (!target || markup.live) return;
    if (!markup.strokes.length) { markNote('Mark the page first.'); return; }
    var screens = [];
    markup.strokes.forEach(function (s) { if (screens.indexOf(s.top) < 0) screens.push(s.top); });
    if (screens.length > MAX_MARK_SHEETS) {
      markNote('Marks on ' + screens.length + ' screens; one message takes ' + MAX_MARK_SHEETS + '. Undo some.');
      return;
    }
    var ready = busyButton('btn-markup-send', 'Sending…');
    markNote('');
    try {
      // Let "Sending…" show before the pictures are drawn.
      await new Promise(function (r) { setTimeout(r, 0); });
      var made = markSheets();
      var l = await ensureLink();
      var attachments = [];
      for (var i = 0; i < made.pngs.length; i++) {
        var up = await l.command({
          type: 'upload_file', name: 'marks-' + (i + 1) + '.png', mime: 'image/png', data: made.pngs[i]
        });
        keepLocalPicture(up.attachment && up.attachment.id, made.pngs[i]);
        attachments.push(up.attachment);
      }
      var text = 'I marked up your answer with my pen. ' +
        (attachments.length > 1 ? 'The pictures show' : 'The picture shows') +
        ' your text as I saw it, with my marks in black: circles, underlines and handwritten notes are my feedback on what they point at.';
      if (made.marked) text += '\n\nWords under or inside my marks (from where I drew, approximate): ' + made.marked;
      var command = { type: 'send_message', session_id: target.session_id, text: text, attachments: attachments };
      if (target.in_run) command.in_run = target.in_run;
      if (target.mid_run) command.mid_run = target.mid_run;
      await l.command(command);
      if (current.view !== 'reader' || current.readerTarget !== target) return;
      stopMarkup();
      if (target.view === 'run') {
        show('run');
        window.scrollTo(0, readerReturn);
        $('run-note').textContent = 'Sent your marks to the agent.';
        loadRun().catch(function () { /* the note stands */ });
        return;
      }
      show('convo');
      renderInlineApprovals();
      $('convo-note').textContent = 'Sent your marks. The reply appears here when it is ready.';
      current.toEnd = true;
      watchConversation(target.session_id, false, false, true);
      await loadHistory();
    } catch (e) {
      markNote(plainError(e));
    } finally {
      ready();
    }
  }

  async function send() {
    var session = current.session;
    var text = writing.mode === 'write' ? '' : $('convo-text').value.trim();
    if (writing.mode === 'write' && !keepLine()) return;
    var handwriting = writing.mode === 'write' && writing.lines.length > 0;
    if (!text && !handwriting) {
      $('convo-note').textContent = writing.mode === 'write' ? 'Write something first.' : 'Type something first.';
      return;
    }
    var ready = busyButton('btn-send', 'Sending…');
    try {
      var l = await ensureLink();
      var attachments = [];
      if (handwriting) attachments = await uploadHandwriting(l, $('convo-note'));
      var command = { type: 'send_message', text: text };
      if (attachments.length) command.attachments = attachments;
      if (session && session.id) command.session_id = session.id;
      var thread = current.replyThread;
      if (thread && session && session.id) command.in_run = thread;
      var result = await l.command(command);
      if (current.view !== 'convo' || current.session !== session) return;
      // Strokes are kept until the daemon took the message.
      if (handwriting) clearAllLines();
      else $('convo-text').value = '';
      if (!session || !session.id) {
        current.session = { id: result.session_id, title: text.slice(0, 40) || 'Handwritten chat' };
        $('convo-title').textContent = current.session.title;
        remember('convo', true);
      }
      $('convo-note').textContent = command.in_run ? 'Sent to ' + $('reply-to-label').textContent.replace(/^Replying to /, '') + '. Its answer appears here.' : 'Sent. The reply appears here when it is ready.';
      current.toEnd = true;
      watchConversation(current.session.id, false, false, true);
      await loadHistory();
    } catch (e) {
      // The draft stays (cleared only once sent); a stale "connected" ends.
      if (e.code === 'no_model') { overview.model_connected = false; renderModelNotice(); }
      $('convo-note').textContent = e.code === 'no_model' ? '' : plainError(e);
    } finally {
      ready();
    }
  }

  // ------------------------------------------------------------------- code
  var PHASE_WORD = { running: 'running', succeeded: 'done', failed: 'failed', stopped: 'stopped' };

  // What the lists show, loaded a page at a time: the daemon's full
  // snapshot lists every conversation (hundreds, ~70 KB) on each refresh,
  // too much for the Kindle's link. A page of conversations is ~2.5 KB.
  var PAGE = 10;
  var overview = { sessions: [], cursor: null, done: false, running_tasks: [], pending_approvals: [] };
  var shown = { chat: PAGE, code: PAGE };

  async function loadSnapshot() {
    var l = await ensureLink();
    var mine = ++loads.code;
    if (!folderProjects) {
      var projects = (await l.command({ type: 'list_projects' })).projects || [];
      folderProjects = {};
      projects.forEach(function (p) { if (p.path) folderProjects[p.id] = true; });
    }
    var glance = (await l.command({ type: 'get_glance' })).glance || {};
    var page = await l.command({ type: 'list_sessions', limit: PAGE * 2 });
    if (mine !== loads.code) return;
    overview = {
      folder_projects: folderProjects,
      sessions: page.sessions || [], cursor: page.next_cursor || null, done: !page.next_cursor,
      running_tasks: glance.running_tasks || [], pending_approvals: glance.pending_approvals || [],
      model_connected: glance.model_connected
    };
    shown = { chat: PAGE, code: PAGE };
    // Fill the open tab's first screen if the first page was mostly the other kind.
    await fillTo(current.view === 'code' ? 'code' : 'chat', PAGE, 3);
    renderSnapshot(overview);
    cacheSave(overview);
    updated(Date.now());
  }

  function ofKind(kind) {
    return sortedSessions(overview.sessions).filter(function (s) {
      return kind === 'code' ? isCoding(s) : !isCoding(s);
    });
  }

  // Fetch further pages until `kind` has `want` conversations, or the end.
  async function fillTo(kind, want, maxPages) {
    var l = await ensureLink();
    for (var i = 0; i < maxPages && !overview.done && ofKind(kind).length < want; i++) {
      var page = await l.command({ type: 'list_sessions', limit: PAGE * 2, cursor: overview.cursor });
      overview.sessions = overview.sessions.concat(page.sessions || []);
      overview.cursor = page.next_cursor || null;
      overview.done = !page.next_cursor;
    }
  }

  async function loadMore(kind) {
    var ready = busyButton('btn-more-' + kind, 'Loading…');
    try {
      shown[kind] += PAGE;
      await fillTo(kind, shown[kind], 5);
      renderSnapshot(overview);
    } catch (e) {
      note(plainError(e, 'Could not load more'));
    } finally {
      ready();
    }
  }

  function moreButton(kind, total) {
    var more = total > shown[kind] || !overview.done;
    var cls = more ? 'btn' : 'btn hidden';
    if ($('btn-more-' + kind).className !== cls) $('btn-more-' + kind).className = cls;
  }

  function renderSnapshot(state) {
    if (state.folder_projects) folderProjects = state.folder_projects;
    if (state !== overview) overview = state;
    renderChats();
    renderApprovals(state);
    renderCode();
  }

  // Code: the coding conversations, those with an agent at work first.
  function renderCode() {
    var coding = ofKind('code');
    var working = {};
    (overview.running_tasks || []).forEach(function (t) { working[t.session_id] = t; });
    var busy = coding.filter(function (s) { return working[s.id]; });
    var rest = coding.filter(function (s) { return !working[s.id]; });
    setText($('code-running'), busy.length ? String(busy.length) : '');
    fillSessions($('running-list'), busy, working, 'running');
    fillSessions($('done-list'), rest.slice(0, shown.code), working, 'done');
    moreButton('code', rest.length);
  }

  function fillSessions(ul, list, working, which) {
    // The same rows as on screen: leave the list alone (e-ink).
    var sig = listSig(list.map(function (s) {
      var task = working[s.id];
      return [s.id, s.title, s.agent, whenOf(s.last_activity_ms), task ? task.description : null];
    }));
    if (sig === listSigs[which]) return;
    listSigs[which] = sig;
    clear(ul);
    list.forEach(function (s) {
      var li = el('li');
      var b = el('button', 'item');
      b.type = 'button';
      b.appendChild(el('span', 'title', s.title || 'Untitled'));
      var task = working[s.id];
      b.appendChild(el('span', 'meta', (s.agent || 'AIDaemon') + ' · ' + whenOf(s.last_activity_ms)));
      if (task && task.description) b.appendChild(el('span', 'meta', 'Working: ' + task.description));
      b.addEventListener('click', function () { openChat(s, 'code'); });
      li.appendChild(b);
      ul.appendChild(li);
    });
    if (!list.length) ul.appendChild(el('li', 'empty muted', 'Nothing here.'));
  }

  // The run screen's line under its title: who, where it is, when, and
  // from its record (`detail`, once loaded) the model and the folder.
  function runMeta(r, detail) {
    var parts = [r.agent || 'AIDaemon'];
    // A hand-off's run opened from its step has no phase until it is known.
    if (r.phase && r.phase !== 'unknown') parts.push(PHASE_WORD[r.phase] || plainWord(r.phase));
    if (r.took) parts.push(r.took);
    else if (r.started_at_ms) parts.push(whenOf(r.started_at_ms));
    if (detail && detail.model) parts.push(detail.model);
    if (detail && detail.working_dir) parts.push(detail.working_dir);
    return parts.join(' · ');
  }

  function runStatus(r) {
    if (r.out_of_usage) {
      var reset = r.out_of_usage.resets_at_ms ? ' · resets ' + whenOf(r.out_of_usage.resets_at_ms) : '';
      return 'Paused: out of agent usage' + reset;
    }
    if (r.reason) return r.reason;
    return '';
  }

  async function openRun(r, isBack) {
    var fromRun = current.view === 'run';
    if (!isBack) {
      if (fromRun && current.run) current.runStack.push(current.run);
      else {
        current.runStack = [];
        current.runBack = current.view === 'convo' ? 'convo' : 'code';
      }
    }
    current.run = r;
    var backBtn = $('btn-run-back');
    if (current.runStack.length) backBtn.textContent = '\u2190 Previous run';
    else backBtn.textContent = current.runBack === 'convo' ? '\u2190 Conversation' : '\u2190 Code';
    $('run-title').textContent = r.label || ((r.agent || 'Agent') + ' run');
    $('run-meta').textContent = runMeta(r, null);
    $('run-status').textContent = runStatus(r);
    $('run-note').textContent = '';
    $('steer-text').value = '';
    clear($('run-steps'));
    clear($('run-extra'));
    clear($('run-result'));
    // The message box shows once the run's record says what it takes.
    $('steer-box').className = 'hidden';
    show('run');
    var actions = $('run-actions');
    clear(actions);
    if (r.phase === 'running' && hasScope('chat')) {
      var stop = el('button', 'btn', 'Stop this run');
      stop.type = 'button';
      stop.addEventListener('click', function () { stopRun(r, stop); });
      actions.appendChild(stop);
    }
    try {
      await loadRun();
    } catch (e) {
      $('run-note').textContent = plainError(e, 'Could not load the run');
    }
  }

  // Finished steps fold together; the step still going and failures stay
  // on their own lines (the app's rule, simplified).
  async function loadRun() {
    var r = current.run;
    if (!r) return;
    var l = await ensureLink();
    var mine = ++loads.run;
    var result = await l.command({ type: 'get_run', run_id: r.id });
    if (mine !== loads.run) return;
    var run = result.run || {};
    var steps = run.steps || [];
    var ul = $('run-steps');
    clear(ul);
    var group = [];
    function flush() {
      if (!group.length) return;
      var g = group;
      group = [];
      if (g.length === 1) { ul.appendChild(stepItem(g[0], markOf(g[0]), running)); return; }
      var li = el('li');
      var b = el('button', 'item');
      b.type = 'button';
      b.appendChild(el('span', 'title', '\u2713 Finished ' + g.length + ' steps  \u25b8'));
      b.appendChild(el('span', 'meta', g[0].words + ' \u2026 ' + g[g.length - 1].words));
      b.addEventListener('click', function () {
        var next = li.nextSibling;
        ul.removeChild(li);
        g.forEach(function (st) { ul.insertBefore(stepItem(st, markOf(st), running), next); });
      });
      li.appendChild(b);
      ul.appendChild(li);
    }
    // RunStepState is snake_case: 'started' (no end on record yet), 'done',
    // 'failed', or 'unknown' from a newer daemon. A started step is going
    // only while the run runs; in an ended run it just has no end recorded.
    var running = r.phase === 'running';
    function markOf(st) {
      if (st.state === 'done') return '\u2713 ';
      if (st.state === 'failed') return '\u2717 ';
      if (st.state === 'started' && running) return '\u25b6 ';
      return '\u2022 ';
    }
    var lastDone = -1;
    steps.forEach(function (st, i) { if (st.state === 'done') lastDone = i; });
    steps.forEach(function (st, i) {
      // A hand-off opens its run: it never folds out of reach.
      if (st.run) { flush(); ul.appendChild(stepItem(st, markOf(st), running)); return; }
      // A failure something finished after was recovered from: it folds.
      if (st.state === 'done' || (st.state === 'failed' && i < lastDone)) { group.push(st); return; }
      flush();
      ul.appendChild(stepItem(st, markOf(st), running));
    });
    flush();
    if (!steps.length) ul.appendChild(el('li', 'empty muted', run.task ? 'Task: ' + run.task : 'No steps recorded.'));
    $('run-meta').textContent = runMeta(r, run);
    $('run-status').textContent = runStatus(r);
    runExtra(run);
    var res = $('run-result');
    clear(res);
    // RunDetail.result is a String (what it reported at its end).
    if (typeof run.result === 'string' && run.result) {
      res.appendChild(el('h3', null, 'Result'));
      var card = el('div', 'msg');
      steerBox(r, run);
      var mode = current.runMode;
      messageBody(card, run.result, r.agent || 'Agent', mode && r.session_id ? {
        view: 'run', session_id: r.session_id, in_run: r.id,
        mid_run: mode === 'steer' || mode === 'queue' ? mode : null
      } : null);
      res.appendChild(card);
    }
    steerBox(r, run);
  }

  // A run's plan (as it last wrote it) and what it asked permission for,
  // one short line each.
  var PLAN_MARK = { done: '\u2713 ', in_progress: '\u25b6 ', pending: '\u25cb ' };
  var PERMISSION_WORD = { allowed: 'Allowed', refused: 'Refused', declined: 'Declined', unanswered: 'Not answered' };
  function runExtra(run) {
    var box = $('run-extra');
    clear(box);
    var plan = run.plan || [];
    if (plan.length) {
      box.appendChild(el('h3', null, 'Plan'));
      var ul = el('ul', 'steps plain');
      plan.forEach(function (p) { ul.appendChild(el('li', null, (PLAN_MARK[p.status] || '\u2022 ') + p.text)); });
      box.appendChild(ul);
    }
    var asked = run.permissions || [];
    if (asked.length) {
      box.appendChild(el('h3', null, 'Permissions it asked for'));
      var pl = el('ul', 'steps plain');
      asked.forEach(function (p) {
        var said = PERMISSION_WORD[p.outcome] || plainWord(p.outcome);
        pl.appendChild(el('li', null, p.label + ' \u2014 ' + said + (p.reason ? ' (' + p.reason + ')' : '')));
      });
      box.appendChild(pl);
    }
  }

  // A step: what it did and the file it names. Only a hand-off (it names
  // the run it started) opens something; the rest are plain lines.
  function stepItem(st, mark, running) {
    var li = el('li');
    var cls = 'item step' + (st.state === 'failed' ? ' step-failed' : '') +
      (st.state === 'started' && running ? ' step-running' : '') + (st.run ? ' step-handoff' : '');
    var b = el(st.run ? 'button' : 'div', cls);
    b.appendChild(el('span', 'title', mark + st.words));
    if (st.path) b.appendChild(el('span', 'meta', st.path));
    if (st.run) {
      b.type = 'button';
      b.appendChild(el('span', 'meta', 'Open ' + (st.agent ? st.agent + '\u2019s' : 'its') + ' run \u25b8'));
      var parent = current.run;
      b.addEventListener('click', function () {
        // Use the conversation's RunSummary when loaded (has real phase,
        // reason, took); else infer phase from the hand-off step itself.
        var known = current.historyRuns && current.historyRuns[st.run];
        if (known) { openRun(known); return; }
        var phase = st.state === 'started' && running ? 'running' :
          (st.state === 'done' ? 'succeeded' : (st.state === 'failed' ? 'failed' : null));
        openRun({ id: st.run, label: (st.agent || 'Agent') + ' run', agent: st.agent || null,
          session_id: parent && parent.session_id, phase: phase });
      });
    }
    li.appendChild(b);
    return li;
  }

  // The message box under a run: steer (or queue after) a running one;
  // continue an ended one whose agent kept its session
  // (RunDetail.can_continue: send_message with in_run, no mid_run); else none.
  function steerBox(r, run) {
    var mode = null;
    if (hasScope('chat')) {
      if (r.phase === 'running') mode = r.accepts_mid_run === false ? 'queue' : 'steer';
      else if (run.can_continue) mode = 'continue';
    }
    current.runMode = mode;
    $('steer-box').className = mode ? '' : 'hidden';
    setText($('steer-label'), mode === 'continue' ? 'Continue it' :
      (mode === 'queue' ? 'Queue a follow-up' : 'Steer it'));
  }

  async function stopRun(r, button) {
    var ready = busyButton(button, 'Stopping…');
    try {
      var l = await ensureLink();
      await l.command({ type: 'stop_turn', session_id: r.session_id });
      r.phase = 'stopped';
      $('run-note').textContent = 'Asked it to stop.';
      clear($('run-actions'));
      await loadRun();
    } catch (e) {
      $('run-note').textContent = plainError(e);
      ready();
    }
  }

  async function steer() {
    var r = current.run;
    var mode = current.runMode;
    var text = $('steer-text').value.trim();
    if (!r || !mode) return;
    // Without its conversation the message would start a new one.
    if (!r.session_id) { $('run-note').textContent = 'Open this run from its conversation to message it.'; return; }
    if (!text) { $('run-note').textContent = 'Type a message first.'; return; }
    var ready = busyButton('btn-steer', 'Sending…');
    try {
      var l = await ensureLink();
      var command = { type: 'send_message', session_id: r.session_id, text: text, in_run: r.id };
      // Into the work running now; a continued run starts from its end.
      if (mode === 'steer') command.mid_run = 'steer';
      else if (mode === 'queue') command.mid_run = 'queue';
      await l.command(command);
      $('steer-text').value = '';
      $('run-note').textContent = mode === 'steer' ? 'Sent to the agent.' :
        (mode === 'queue' ? 'Queued for when this run finishes.' : 'Sent. It goes on from where it ended.');
    } catch (e) { $('run-note').textContent = plainError(e); }
    finally { ready(); }
  }

  async function loadNewCodeOptions() {
    try {
      var l = await ensureLink();
      var projects = (await l.command({ type: 'list_projects' })).projects || [];
      var options = (await l.command({ type: 'list_models' })).options || {};
      var p = $('project');
      var prevProject = p.value;
      clear(p);
      projects.filter(function (x) { return x.path; }).forEach(function (x) {
        var o = el('option', null, x.name);
        o.value = x.id;
        p.appendChild(o);
      });
      if (prevProject) p.value = prevProject;
      var a = $('agent');
      var prevAgent = a.value;
      clear(a);
      (options.agents || []).forEach(function (x) {
        var o = el('option', null, x.name);
        o.value = x.id;
        a.appendChild(o);
      });
      if (prevAgent) a.value = prevAgent;
      if (!a.options.length) $('newcode-note').textContent = 'No coding agent is ready on your computer. Set one up in the AIDaemon app there.';
      else if (!p.options.length) $('newcode-note').textContent = 'No project with a folder yet.';
    } catch (e) { $('newcode-note').textContent = plainError(e); }
  }

  async function openNewCode() {
    $('newcode-note').textContent = '';
    setMode('type', 'newcode');
    show('newcode');
    await loadNewCodeOptions();
  }

  async function startCode() {
    var writingHere = writing.form === 'newcode' && writing.mode === 'write';
    if (writingHere && !keepLine()) return;
    var text = writingHere ? '' : $('newcode-text').value.trim();
    var handwriting = writingHere && writing.lines.length > 0;
    var project = $('project').value;
    var agent = $('agent').value;
    if ((!text && !handwriting) || !project || !agent) {
      $('newcode-note').textContent = 'Pick a project and an agent, and say what to do.';
      return;
    }
    var ready = busyButton('btn-start-code', 'Starting…');
    try {
      var l = await ensureLink();
      var command = { type: 'send_message', text: text, project_id: project, model: { mode: 'agent', agent: agent } };
      if (handwriting) command.attachments = await uploadHandwriting(l, $('newcode-note'));
      var result = await l.command(command);
      if (current.view !== 'newcode') return;
      if (handwriting) clearAllLines();
      else $('newcode-text').value = '';
      await openChat({ id: result.session_id, title: text.slice(0, 40) || 'Handwritten session', agent: agent }, 'code', true);
    } catch (e) {
      $(current.view === 'convo' ? 'convo-note' : 'newcode-note').textContent = plainError(e);
    } finally {
      ready();
    }
  }

  // -------------------------------------------------------------- terminals
  // The owner's own terminals, as text: a reader the owner allowed reads
  // a terminal's screen and sends it a line or a key. Nothing here starts
  // a terminal; the daemon checks the grant on every request.
  function terminalName(t) {
    return t.program || t.title || 'Shell';
  }

  function terminalMeta(t) {
    var state = t.exit_code === undefined || t.exit_code === null ? 'running' : 'ended';
    return (t.folder || '') + ' · ' + state + ' · ' + whenOf(t.started_at_ms);
  }

  async function loadTerminals() {
    var ul = $('terminal-list');
    try {
      var l = await ensureLink();
      var list = (await l.command({ type: 'list_terminals' })).terminals || [];
      $('terminal-note').textContent = '';
      clear(ul);
      list.forEach(function (t) {
        var li = el('li');
        var b = el('button', 'item');
        b.type = 'button';
        b.appendChild(el('span', 'title', terminalName(t)));
        b.appendChild(el('span', 'meta', terminalMeta(t)));
        b.addEventListener('click', function () { openTerm(t); });
        li.appendChild(b);
        ul.appendChild(li);
      });
      if (!list.length) ul.appendChild(el('li', 'empty muted', 'No terminals open.'));
      updated(Date.now());
    } catch (e) { $('terminal-note').textContent = plainError(e); }
  }

  function renderScreen(screen) {
    var t = screen.shell;
    current.terminal = t;
    setText($('term-title'), terminalName(t));
    setText($('term-meta'), terminalMeta(t));
    var pre = $('term-screen');
    var text = (screen.lines || []).join('\n');
    if (pre.textContent === text) return false;
    pre.textContent = text;
    return true;
  }

  // Returns whether the screen changed.
  async function readTerm() {
    if (!current.terminal) return false;
    try {
      var l = await ensureLink();
      var changed = renderScreen((await l.command({ type: 'read_terminal', shell_id: current.terminal.id })).screen);
      $('term-note').textContent = '';
      return changed;
    } catch (e) { $('term-note').textContent = plainError(e); return false; }
  }

  // While a terminal is open it is read again by itself, every few seconds
  // while it changes (a program at work) and less often once it has been
  // still for a minute. Only a changed screen is redrawn (e-ink).
  var TERM_WATCH_MS = 3000;
  var TERM_QUIET_MS = 15000;
  var termWatch = null;

  function watchTerm() {
    stopTermWatch();
    var still = 0;
    var token = {};
    termWatch = token;
    var next = function () {
      if (termWatch !== token) return;
      token.timer = setTimeout(async function () {
        if (termWatch !== token || current.view !== 'term') return;
        if (document.hidden) { next(); return; }
        still = (await readTerm()) ? 0 : still + 1;
        next();
      }, still >= 20 ? TERM_QUIET_MS : TERM_WATCH_MS);
    };
    next();
  }

  function stopTermWatch() {
    if (termWatch && termWatch.timer) clearTimeout(termWatch.timer);
    termWatch = null;
  }

  async function openTerm(t) {
    current.terminal = t;
    setText($('term-title'), terminalName(t));
    setText($('term-meta'), t.folder ? terminalMeta(t) : '');
    setText($('term-screen'), '');
    $('term-note').textContent = '';
    show('term');
    await readTerm();
    watchTerm();
  }

  // A new terminal: one of the programs the daemon offers (a shell
  // alone first), in one of its folders, at the width this page shows.
  async function openNewTerm() {
    $('newterm-note').textContent = '';
    show('newterm');
    await loadNewTermOptions();
  }

  async function loadNewTermOptions() {
    try {
      var l = await ensureLink();
      var options = (await l.command({ type: 'get_terminal_options' })).options || {};
      var p = $('newterm-program');
      var prevProgram = p.value;
      clear(p);
      var shell = el('option', null, 'Shell');
      shell.value = '';
      p.appendChild(shell);
      (options.programs || []).forEach(function (x) {
        var o = el('option', null, x.name);
        o.value = x.id;
        p.appendChild(o);
      });
      if (prevProgram) p.value = prevProgram;
      var f = $('newterm-folder');
      var prevFolder = f.value;
      clear(f);
      (options.folders || []).forEach(function (x) {
        var o = el('option', null, x);
        o.value = x;
        f.appendChild(o);
      });
      if (prevFolder) f.value = prevFolder;
    } catch (e) { $('newterm-note').textContent = plainError(e); }
  }

  // The terminal's size in cells, measured in its own screen box (shown,
  // empty): as wide as the box, and as tall as the screen has room for
  // above the keys and the line to send, so nothing runs off its edge and
  // a coding agent's input sits right under its output.
  function termCells() {
    var pre = $('term-screen');
    var cs = getComputedStyle(pre);
    var probe = el('span', null, '0000000000');
    probe.style.font = cs.font;
    probe.style.whiteSpace = 'pre';
    probe.style.position = 'absolute';
    probe.style.visibility = 'hidden';
    document.body.appendChild(probe);
    var cell = probe.getBoundingClientRect().width / 10 || 9;
    document.body.removeChild(probe);
    var px = function (v) { return parseFloat(v) || 0; };
    var inner = pre.clientWidth - px(cs.paddingLeft) - px(cs.paddingRight);
    var line = px(cs.lineHeight) || 20;
    var box = pre.getBoundingClientRect();
    var below = $('view-term').getBoundingClientRect().bottom - box.bottom;
    var room = window.innerHeight - box.top - below - px(cs.paddingTop) - px(cs.paddingBottom) -
      px(cs.borderTopWidth) - px(cs.borderBottomWidth) - 8;
    var clamp = function (n, lo, hi) { return Math.max(lo, Math.min(hi, n)); };
    return { cols: clamp(Math.floor(inner / cell), 30, 200), rows: clamp(Math.floor(room / line), 10, 80) };
  }

  async function startTerm() {
    var ready = busyButton('btn-start-term', 'Starting…');
    $('newterm-note').textContent = '';
    var program = $('newterm-program');
    try {
      var l = await ensureLink();
      // The terminal's screen, empty, to measure it at this page's size.
      current.terminal = null;
      setText($('term-title'), program.options[program.selectedIndex] ? program.options[program.selectedIndex].textContent : 'Shell');
      setText($('term-meta'), 'Starting…');
      setText($('term-screen'), '');
      $('term-note').textContent = '';
      show('term', true);
      var size = termCells();
      var command = { type: 'open_terminal', cols: size.cols, rows: size.rows };
      if ($('newterm-program').value) command.program = $('newterm-program').value;
      if ($('newterm-folder').value) command.folder = $('newterm-folder').value;
      var opened = await l.command(command);
      if (current.view !== 'term' || current.terminal) return;
      await openTerm(opened.shell);
    } catch (e) {
      show('newterm', true);
      $('newterm-note').textContent = plainError(e);
    } finally {
      ready();
    }
  }

  async function termSend(input, triggerEl) {
    if (!current.terminal) return;
    var ready = busyButton(triggerEl, 'Sending…');
    try {
      var l = await ensureLink();
      var result = await l.command({ type: 'type_in_terminal', shell_id: current.terminal.id, input: input });
      renderScreen(result.screen);
      $('term-note').textContent = '';
      return true;
    } catch (e) {
      $('term-note').textContent = plainError(e);
      return false;
    } finally {
      ready();
    }
  }

  async function sendLine() {
    var text = $('term-line').value;
    if (!text) return;
    if (await termSend({ type: 'line', text: text }, $('btn-term-send'))) $('term-line').value = '';
  }

  // -------------------------------------------------------------- approvals
  var approvals = [];
  var approvalPoll = null;

  function applyGlance(glance) {
    overview.pending_approvals = glance.pending_approvals || [];
    overview.running_tasks = glance.running_tasks || [];
    overview.model_connected = glance.model_connected;
    renderApprovals(overview);
    renderCode();
    renderModelNotice();
  }

  function startApprovalPolling() {
    if (approvalPoll !== null) return;
    var checking = false;
    var timer = setInterval(async function () {
      if (checking || approvalPoll !== timer) return;
      checking = true;
      try {
        var glance = (await (await ensureLink()).command({ type: 'get_glance' })).glance || {};
        if (approvalPoll === timer) applyGlance(glance);
      } catch (e) {
        // Retry on the next poll.
      } finally {
        checking = false;
      }
    }, 45000);
    approvalPoll = timer;
  }

  function stopApprovalPolling() {
    if (approvalPoll === null) return;
    clearInterval(approvalPoll);
    approvalPoll = null;
  }

  function renderApprovals(state) {
    approvals = state.pending_approvals || [];
    setText($('approval-count'), approvals.length ? String(approvals.length) : '');
    // Chat's count: the conversations with work running that are not
    // coding ones (Code counts those). A task whose conversation is not
    // among the pages loaded counts here: the busy conversation is nearly
    // always a recent one, so it is loaded and its kind known; and work
    // whose kind is unknown should still show somewhere rather than nowhere.
    var known = {};
    (state.sessions || []).forEach(function (s) { known[s.id] = s; });
    var chatBusy = {};
    (state.running_tasks || []).forEach(function (t) {
      var s = known[t.session_id];
      if (!s || !isCoding(s)) chatBusy[t.session_id] = true;
    });
    var running = Object.keys(chatBusy).length;
    setText($('chat-working'), running ? String(running) : '');
    var ul = $('approval-list');
    // The same cards as on screen: leave the list alone (e-ink).
    var sig = listSig(approvals.map(function (a) { return [a.id, a.summary, a.risk, whenOf(a.requested_at_ms)]; }));
    if (sig === listSigs.approvals) return;
    listSigs.approvals = sig;
    clear(ul);
    approvals.forEach(function (a) {
      var li = el('li');
      var b = el('button', 'item');
      b.type = 'button';
      b.appendChild(el('span', 'title', a.summary));
      b.appendChild(el('span', 'meta', riskWord(a.risk) + ' · Asked ' + whenOf(a.requested_at_ms)));
      b.addEventListener('click', function () { current.approvalFrom = null; openApproval(a); });
      li.appendChild(b);
      ul.appendChild(li);
    });
    if (!approvals.length) ul.appendChild(el('li', 'empty muted', 'Nothing is waiting on you.'));
  }

  function renderWarnings(ulId, warnings) {
    var ul = $(ulId);
    clear(ul);
    (warnings || []).forEach(function (w) {
      if (w) ul.appendChild(el('li', null, w));
    });
  }

  function openApproval(a) {
    current.approval = a;
    var back = document.querySelector('#view-approval [data-back]');
    var fromConvo = current.approvalFrom === 'convo';
    back.setAttribute('data-back', fromConvo ? 'convo' : 'approvals');
    back.textContent = fromConvo ? '\u2190 Conversation' : '\u2190 Approvals';
    $('ap-title').textContent = a.summary;
    var t = $('ap-details');
    clear(t);
    var rows = [['Risk', riskWord(a.risk)], ['Kind', kindWord(a.kind)], ['Asked', whenOf(a.requested_at_ms)]];
    if (a.expires_at_ms) rows.push(['Expires', whenOf(a.expires_at_ms)]);
    if (a.channel) rows.push(['Also in', channelWord(a.channel)]);
    rows.forEach(function (row) {
      var tr = el('tr');
      tr.appendChild(el('th', null, row[0]));
      tr.appendChild(el('td', null, row[1]));
      t.appendChild(tr);
    });
    renderWarnings('ap-warnings', a.warnings);
    $('ap-exact').textContent = a.detail || a.summary;
    // Whether to offer Approve. The daemon (approvals.rs `resolve`) lets an
    // e-ink device allow only an agent's call ('command'), once, at or
    // below the device's risk ceiling; the sign-in's grant says that
    // ceiling (AccessGrant.risk_ceiling: Medium for a new e-ink device,
    // higher if the owner raised it) and scopes. The card's `options` are
    // not filtered per device, so the page judges with scopes + ceiling,
    // and the daemon still decides: a refusal comes back as its own message.
    // Critical is never approved from here. Before any sign-in (a page
    // drawn from the cache) the ceiling is taken as Medium.
    var canApproveScope = hasScope('approve');
    var RANK = { low: 1, medium: 2, high: 3, critical: 4 };
    var ceiling = riskCeiling === 'none' ? 3 : (RANK[riskCeiling || 'medium'] || 2);
    var rank = RANK[a.risk] || 4;
    var mayApprove = canApproveScope && (a.options || []).indexOf('approve_once') >= 0 && a.kind === 'command' &&
      rank < 4 && rank <= ceiling;
    $('btn-approve').style.display = mayApprove ? '' : 'none';
    $('btn-deny').style.display = canApproveScope ? '' : 'none';
    $('ap-note').textContent = !canApproveScope
      ? 'This Kindle is set to view only. Answer this on your phone or computer, or raise access in the app.'
      : (mayApprove ? '' : 'Approve this on your phone or computer. You can deny it from here.');
    show('approval');
  }

  var resolving = false;
  async function resolve(decision, triggerEl) {
    if (resolving) return;
    var a = current.approval;
    if (!a) return;
    resolving = true;
    var back = current.approvalFrom || 'approvals';
    var view = current.view;
    var session = current.session;
    var ready = busyButton(triggerEl, decision === 'deny' ? 'Denying…' : 'Approving…');
    var other = triggerEl === $('btn-deny') ? $('btn-approve') : null;
    if (other) other.disabled = true;
    var feedback;
    var failed = false;
    try {
      var l = await ensureLink();
      await l.command({ type: 'resolve_approval', approval_id: a.id, decision: decision });
      feedback = (decision === 'deny' ? 'Denied: ' : 'Approved once: ') + a.summary;
      overview.pending_approvals = overview.pending_approvals.filter(function (x) { return x.id !== a.id; });
      renderApprovals(overview);
    } catch (e) {
      failed = true;
      feedback = plainError(e);
    } finally {
      ready();
      if (other) other.disabled = false;
      resolving = false;
    }
    if (current.view !== view || current.session !== session || current.approval !== a) return;
    if (failed && (view === 'approval' || view === 'confirm')) {
      if (view === 'confirm') show('approval');
      $('ap-note').textContent = feedback;
      return;
    }
    current.approvalFrom = null;
    if (back === 'convo') {
      if (view !== 'convo') resumeConversation(true);
      else {
        renderInlineApprovals();
        watchConversation(session.id, false, true);
      }
      $('convo-note').textContent = feedback;
      return;
    }
    show('approvals');
    note(feedback);
  }

  // ------------------------------------------------------------------ setup
  function updated(at) {
    var labels = document.querySelectorAll('.updated');
    for (var i = 0; i < labels.length; i++) labels[i].textContent = 'Updated ' + timeOf(at);
  }

  async function refreshAll() {
    note('');
    try {
      if (current.view === 'convo') {
        // Only while it says no model: has one been connected since?
        if (overview.model_connected === false) applyGlance((await (await ensureLink()).command({ type: 'get_glance' })).glance || {});
        await loadHistory();
      }
      else if (current.view === 'run') await loadRun();
      else if (current.view === 'newcode') await loadNewCodeOptions();
      else if (current.view === 'terminal') await loadTerminals();
      else if (current.view === 'newterm') await loadNewTermOptions();
      else if (current.view === 'term') await readTerm();
      else await loadSnapshot();
    } catch (e) {
      if (e.message !== 'Not paired') { link = null; note(plainError(e, 'Could not refresh')); setLink('offline'); }
    }
  }

  function init() {
    $('link-state').addEventListener('click', function () {
      if (!this.disabled) refreshAll();
    });
    var tabs = document.querySelectorAll('.tab');
    for (var i = 0; i < tabs.length; i++) {
      tabs[i].addEventListener('click', function () {
        show(this.getAttribute('data-view'));
        refreshAll();
      });
    }
    var backs = document.querySelectorAll('[data-back]');
    for (var j = 0; j < backs.length; j++) {
      backs[j].addEventListener('click', function () {
        var back = this.getAttribute('data-back');
        if (back === 'convo') resumeConversation(false);
        else show(back);
      });
    }
    $('btn-run-back').addEventListener('click', function () {
      if (current.runStack.length) { openRun(current.runStack.pop(), true); return; }
      if (current.runBack === 'convo') resumeConversation(false);
      else show('code');
    });
    var refreshes = document.querySelectorAll('[data-refresh]');
    for (var k = 0; k < refreshes.length; k++) refreshes[k].addEventListener('click', refreshAll);
    $('btn-pair').addEventListener('click', pair);
    $('btn-new-chat').addEventListener('click', function () { openChat(null, 'chat'); });
    $('btn-convo-back').addEventListener('click', function () {
      // Undo the step that opened it, so the back button and this agree.
      if (current.pushed) { current.pushed = false; history.back(); return; }
      show(current.from || 'chat');
      refreshAll();
    });
    $('btn-send').addEventListener('click', send);
    $('btn-reply-cancel').addEventListener('click', function () { replyTo(null); });
    $('mode-type').addEventListener('click', function () { setMode('type', 'convo'); });
    $('mode-write').addEventListener('click', function () { setMode('write', 'convo'); });
    $('nc-mode-type').addEventListener('click', function () { setMode('type', 'newcode'); });
    $('nc-mode-write').addEventListener('click', function () { setMode('write', 'newcode'); });
    $('btn-next-line').addEventListener('click', keepLine);
    $('btn-clear-line').addEventListener('click', clearStrip);
    $('btn-undo-line').addEventListener('click', undoLine);
    $('btn-clear-all').addEventListener('click', clearAllLines);
    setupStrip();
    $('btn-page-down').addEventListener('click', function () { pageBy(1); });
    $('btn-page-up').addEventListener('click', function () { pageBy(-1); });
    setupMarkup();
    $('btn-reader-back').addEventListener('click', function () {
      if (current.readerFrom === 'convo') { resumeConversation(false); return; }
      show(current.readerFrom || 'code');
      window.scrollTo(0, readerReturn);
    });
    setMode('type', 'convo');
    $('btn-new-code').addEventListener('click', openNewCode);
    $('btn-more-chat').addEventListener('click', function () { loadMore('chat'); });
    $('btn-more-code').addEventListener('click', function () { loadMore('code'); });
    $('btn-start-code').addEventListener('click', startCode);
    $('btn-steer').addEventListener('click', steer);
    $('btn-term-refresh').addEventListener('click', readTerm);
    $('btn-new-term').addEventListener('click', openNewTerm);
    $('btn-start-term').addEventListener('click', startTerm);
    $('btn-term-send').addEventListener('click', sendLine);
    $('term-line').addEventListener('keydown', function (e) {
      if (e.key === 'Enter') { e.preventDefault(); sendLine(); }
    });
    var keys = document.querySelectorAll('[data-key]');
    for (var q = 0; q < keys.length; q++) {
      keys[q].addEventListener('click', function () {
        termSend({ type: 'key', key: this.getAttribute('data-key') }, this);
      });
    }
    $('btn-approve').addEventListener('click', function () {
      $('cf-text').textContent = current.approval.summary;
      renderWarnings('cf-warnings', current.approval.warnings);
      $('cf-exact').textContent = current.approval.detail || current.approval.summary;
      show('confirm');
    });
    $('btn-confirm').addEventListener('click', function () { resolve('approve_once', $('btn-confirm')); });
    $('btn-deny').addEventListener('click', function () { resolve('deny', $('btn-deny')); });

    if (!BRIDGE || !B) { note('This page is missing its configuration.'); return; }
    // Paint the last visit's screen at once, then refresh it.
    var last = cacheLoad();
    if (last && last.snapshot) {
      renderSnapshot(last.snapshot);
      updated(last.at);
    }
    window.addEventListener('popstate', function () { if (!followRoute()) refreshAll(); });
    // An address typed or changed by hand.
    window.addEventListener('hashchange', function () {
      var view = current.view;
      if (routeOf(view) !== window.location.hash) { if (!followRoute()) refreshAll(); }
    });
    dbGet('pinned').then(function (pinned) {
      if (!pinned) { show('pair'); setLink('not paired'); return; }
      // A conversation loads itself; a list refreshes.
      if (!followRoute()) refreshAll();
    }).catch(function () { show('pair'); });
  }

  init();
})();
