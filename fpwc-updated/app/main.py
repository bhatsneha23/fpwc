from fastapi import FastAPI
from app.routes.chat import router

app = FastAPI(title="Study materials chat")
app.include_router(router)
