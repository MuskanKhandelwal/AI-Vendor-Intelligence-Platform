"""Create and manage API users from the command line.

There is no self-service signup on purpose: this is an internal tool with a
handful of named people, so accounts are created deliberately by whoever runs
the system rather than by anyone who finds the URL.

Usage:
    python collector/manage_users.py list
    python collector/manage_users.py add alice@example.com --role analyst
    python collector/manage_users.py passwd alice@example.com
    python collector/manage_users.py role alice@example.com viewer
    python collector/manage_users.py disable alice@example.com

The password is always prompted for, never passed as an argument, so it does
not end up in shell history or the process list.
"""

import argparse
import getpass
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

try:  # collector/ on sys.path
    from settings import configure_logging, settings
except ImportError:  # imported as collector.manage_users
    from collector.settings import configure_logging, settings

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from api.auth import ROLES, create_user, get_user, hash_password  # noqa: E402

try:
    import db
except ImportError:
    import collector.db as db


def _prompt_password() -> str:
    first = getpass.getpass("Password: ")
    if len(first) < 8:
        sys.exit("Password must be at least 8 characters.")
    if first != getpass.getpass("Confirm:  "):
        sys.exit("Passwords did not match.")
    return first


def cmd_list(_args) -> None:
    conn = db.get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT email, role, is_active, created_at::date
                   FROM app_users ORDER BY role DESC, email"""
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    if not rows:
        print("No users yet. Create one with:  manage_users.py add <email> --role analyst")
        return
    print(f"{'email':34}{'role':10}{'active':8}created")
    for email, role, active, created in rows:
        print(f"{email:34}{role:10}{'yes' if active else 'no':8}{created}")


def cmd_add(args) -> None:
    if get_user(args.email):
        sys.exit(f"{args.email} already exists. Use `passwd` or `role` instead.")
    password = _prompt_password()
    user_id = create_user(args.email, password, args.role)
    print(f"Created {args.email} as {args.role} (id {user_id}).")


def cmd_passwd(args) -> None:
    if not get_user(args.email):
        sys.exit(f"No such user: {args.email}")
    password = _prompt_password()
    conn = db.get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE app_users SET password_hash = %s WHERE email = %s",
                    (hash_password(password), args.email.strip().lower()),
                )
    finally:
        conn.close()
    print(f"Password updated for {args.email}.")


def _set_field(email: str, column: str, value) -> None:
    if not get_user(email):
        sys.exit(f"No such user: {email}")
    conn = db.get_connection()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"UPDATE app_users SET {column} = %s WHERE email = %s",
                    (value, email.strip().lower()),
                )
    finally:
        conn.close()


def cmd_role(args) -> None:
    _set_field(args.email, "role", args.role)
    print(f"{args.email} is now {args.role}.")


def cmd_disable(args) -> None:
    _set_field(args.email, "is_active", False)
    print(f"{args.email} disabled; existing tokens expire on their own.")


def main() -> None:
    configure_logging()
    settings.require("postgres", "auth")
    db.create_tables()

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="show all users").set_defaults(func=cmd_list)

    p_add = sub.add_parser("add", help="create a user")
    p_add.add_argument("email")
    p_add.add_argument("--role", choices=ROLES, default="viewer")
    p_add.set_defaults(func=cmd_add)

    p_pw = sub.add_parser("passwd", help="change a password")
    p_pw.add_argument("email")
    p_pw.set_defaults(func=cmd_passwd)

    p_role = sub.add_parser("role", help="change a role")
    p_role.add_argument("email")
    p_role.add_argument("role", choices=ROLES)
    p_role.set_defaults(func=cmd_role)

    p_dis = sub.add_parser("disable", help="deactivate a user")
    p_dis.add_argument("email")
    p_dis.set_defaults(func=cmd_disable)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
