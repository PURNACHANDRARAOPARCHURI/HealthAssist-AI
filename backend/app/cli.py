"""Operational commands.

    python -m app.cli bootstrap                       create the admin from ADMIN_EMAIL / ADMIN_PASSWORD
    python -m app.cli create-admin EMAIL PASSWORD     create or promote an admin explicitly
    python -m app.cli create-user EMAIL PASSWORD --role clinician [--name NAME]
                                                      create a non-admin account if it does not exist

Admins cannot self-register (the public form only offers non-privileged roles), so this is the
only way to create one.
"""

import argparse
import asyncio
import sys

from sqlalchemy import select

from app.core.config import settings
from app.core.security import hash_password
from app.db.models import Role, User
from app.db.session import SessionLocal, engine


async def ensure_admin(email: str, password: str, full_name: str = "Administrator") -> str:
    email = email.strip().lower()
    if len(password) < 10:
        raise SystemExit("Admin password must be at least 10 characters.")
    async with SessionLocal() as db:
        user = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
        if user is None:
            db.add(User(email=email, password_hash=hash_password(password), full_name=full_name, role=Role.admin))
            outcome = "created"
        elif user.role != Role.admin:
            user.role = Role.admin
            outcome = "promoted"
        else:
            outcome = "exists"
        await db.commit()
    return outcome


async def ensure_user(email: str, password: str, full_name: str, role: Role) -> str:
    """Create the account if the email is free; an existing account is left unchanged."""
    email = email.strip().lower()
    if len(password) < 10:
        raise SystemExit("Password must be at least 10 characters.")
    async with SessionLocal() as db:
        if (await db.execute(select(User).where(User.email == email))).scalar_one_or_none() is not None:
            return "exists"
        db.add(User(email=email, password_hash=hash_password(password), full_name=full_name, role=role))
        await db.commit()
    return "created"


async def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap")
    ca = sub.add_parser("create-admin")
    ca.add_argument("email")
    ca.add_argument("password")
    ca.add_argument("--name", default="Administrator")
    cu = sub.add_parser("create-user")
    cu.add_argument("email")
    cu.add_argument("password")
    cu.add_argument("--role", default="clinician", choices=["patient", "clinician", "radiologist", "researcher"])
    cu.add_argument("--name", default="Demo User")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "bootstrap":
            if not (settings.admin_email and settings.admin_password
                    and settings.admin_password.get_secret_value()):
                print("bootstrap: ADMIN_EMAIL / ADMIN_PASSWORD not set, skipping admin creation")
                return 0
            outcome = await ensure_admin(settings.admin_email, settings.admin_password.get_secret_value())
            print(f"bootstrap: admin {settings.admin_email} {outcome}")
        elif args.cmd == "create-user":
            outcome = await ensure_user(args.email, args.password, args.name, Role(args.role))
            print(f"{args.role} {args.email} {outcome}")
        else:
            print(f"admin {args.email} {await ensure_admin(args.email, args.password, args.name)}")
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
