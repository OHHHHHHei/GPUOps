"""Read file times for declared result paths in a disposable process.

A stalled network mount can block a filesystem call forever, so the caller runs
this script with a deadline. It uses only the standard library and never opens
the files. Each result is one line, so earlier answers survive a timeout.
"""

import json
import os
import stat
import sys

MAX_ENTRIES = 1000


def probe(path):
    try:
        info = os.stat(path)
        if stat.S_ISREG(info.st_mode):
            return {"modified_ns": info.st_mtime_ns, "size_bytes": info.st_size}
        if not stat.S_ISDIR(info.st_mode):
            return {"error": "not a regular file or directory"}
        newest = None
        with os.scandir(path) as entries:
            for count, entry in enumerate(entries):
                if count >= MAX_ENTRIES:
                    # A partial scan could miss the newest entry.
                    return {"error": f"the directory has more than {MAX_ENTRIES} entries"}
                modified = entry.stat(follow_symlinks=False).st_mtime_ns
                newest = modified if newest is None else max(newest, modified)
        return {"modified_ns": newest, "size_bytes": None}
    except (FileNotFoundError, NotADirectoryError):
        return {"modified_ns": None, "size_bytes": None}
    except OSError as error:
        return {"error": error.strerror or type(error).__name__}
    except ValueError as error:
        return {"error": str(error)}


if __name__ == "__main__":
    for item in json.load(sys.stdin):
        print(json.dumps([item, probe(item)]), flush=True)
