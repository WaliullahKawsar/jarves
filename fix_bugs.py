"""Fix bugs in chat_service.py"""
src = open('app/services/chat_service.py', encoding='utf-8').read()

# Fix 1: load_session_from_disk - double-append bug
# Original code appends ChatMessage twice per msg entry.
# Keep only one append with sanitized role/content.
old1 = (
    "             messages.append(ChatMessage(role=role, content=content))\r\n"
    "             role = role if role in [\"user\", \"assistant\"] else \"user\"\r\n"
    "             content = msg.get(\"content\")\r\n"
    "             content = content if isinstance(content, str) else (content or \"\")\r\n"
    "             messages.append(ChatMessage(role=role, content=content))"
)
new1 = (
    "             role = role if role in [\"user\", \"assistant\"] else \"user\"\r\n"
    "             content = content if isinstance(content, str) else (content or \"\")\r\n"
    "             messages.append(ChatMessage(role=role, content=content))"
)

if old1 in src:
    src = src.replace(old1, new1, 1)
    print("Fix 1 (double-append) applied OK")
else:
    print("Fix 1 NOT FOUND - checking line endings...")
    old1_lf = old1.replace('\r\n', '\n')
    if old1_lf in src:
        src = src.replace(old1_lf, new1.replace('\r\n', '\n'), 1)
        print("Fix 1 applied (LF variant)")
    else:
        print("Fix 1 STILL NOT FOUND - skipping")

# Fix 2: get_or_create_session - stores under None key instead of new_session_id
old2 = (
    "            self.sessions[session_id] = []\r\n"
    "            logger.info(f\"Created new session: {session_id}\")\r\n"
    "            return new_session_id"
)
new2 = (
    "            self.sessions[new_session_id] = []\r\n"
    "            logger.info(f\"Created new session: {new_session_id}\")\r\n"
    "            return new_session_id"
)

if old2 in src:
    src = src.replace(old2, new2, 1)
    print("Fix 2 (wrong key) applied OK")
else:
    old2_lf = old2.replace('\r\n', '\n')
    if old2_lf in src:
        src = src.replace(old2_lf, new2.replace('\r\n', '\n'), 1)
        print("Fix 2 applied (LF variant)")
    else:
        print("Fix 2 NOT FOUND - skipping")

open('app/services/chat_service.py', 'w', encoding='utf-8').write(src)
print("Done writing file.")
