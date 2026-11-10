from fastapi import APIRouter

from app.api.v1 import analytics, auth, chat, documents, images, patients, search

router = APIRouter()
router.include_router(auth.router, prefix="/auth", tags=["auth"])
router.include_router(patients.router, prefix="/patients", tags=["patients"])
router.include_router(documents.router, prefix="/documents", tags=["documents"])
router.include_router(images.router, prefix="/images", tags=["images"])
router.include_router(chat.router, tags=["chat"])
router.include_router(search.router, prefix="/search", tags=["search"])
router.include_router(analytics.router, prefix="/analytics", tags=["analytics"])
