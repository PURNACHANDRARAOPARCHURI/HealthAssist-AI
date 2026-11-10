import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditLog


async def audit(db: AsyncSession, user_id: uuid.UUID | None, action: str, resource_type: str,
                resource_id: str | uuid.UUID | None = None, ip: str | None = None,
                meta: dict | None = None, commit: bool = True) -> None:
    db.add(AuditLog(user_id=user_id, action=action, resource_type=resource_type,
                    resource_id=str(resource_id) if resource_id else None, ip=ip, meta=meta))
    if commit:
        await db.commit()
