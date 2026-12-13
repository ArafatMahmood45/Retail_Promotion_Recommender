"""Single-server production entry point; local development still uses api:app."""
from pathlib import Path
from fastapi import APIRouter
from fastapi.routing import APIRoute
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from api import app

DIST = Path(__file__).resolve().parent / 'frontend_dist'
# Preserve the original API endpoints and expose same-origin /api aliases.
api_router = APIRouter()
api_router.routes.extend(route for route in app.routes if isinstance(route, APIRoute))
app.include_router(api_router, prefix='/api', include_in_schema=False)
# The browser home page replaces only the original JSON root in production.
app.router.routes[:] = [route for route in app.routes if not (isinstance(route, APIRoute) and route.path == '/')]

@app.get('/', include_in_schema=False)
@app.get('/stores', include_in_schema=False)
@app.get('/stores/{store_id}', include_in_schema=False)
@app.get('/for-you', include_in_schema=False)
@app.get('/profile', include_in_schema=False)
@app.get('/offers', include_in_schema=False)
@app.get('/offers/{promotion_id}', include_in_schema=False)
@app.get('/cart', include_in_schema=False)
@app.get('/checkout', include_in_schema=False)
@app.get('/order-confirmation/{reference}', include_in_schema=False)
@app.get('/saved', include_in_schema=False)
def frontend(store_id: str = '', promotion_id: str = '', reference: str = ''):
    return FileResponse(DIST / 'index.html')

app.mount('/', StaticFiles(directory=DIST), name='frontend-assets')
