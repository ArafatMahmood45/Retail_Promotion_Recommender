# Square One Deals — presentation-ready shopping interface

React frontend connected to the original FastAPI API, PyTorch history-aware model and SQLite demo interaction store.

## Start locally (development)

From the project root (PowerShell):

```powershell
.\retail_venv\Scripts\Activate.ps1
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open a second terminal in the project root:

```powershell
cd square-one-deals
npm ci
npm run dev
```

Open http://localhost:5173. The Vite proxy sends API requests to port 8000. If the environment is not set up yet, install the dependencies from requirements-docker.txt plus the CPU PyTorch package (see the Dockerfile).

## Presentation walkthrough

1. Start on Discover. Use the search bar or category filters to browse the 50 retail stores and their available promotions.
2. Select Shopper 1 and August 21, 2026. Navigate to For You to view the top 10 personalized promotions based on the shopper's historical interactions.
3. Browse footwear promotions from Browns Shoes, Skechers and SoftMoc. View and save selected offers, then return to For You to observe how the recommendations adapt to the shopper's recent interactions.
4. Repeat the process for Shopper 3 using beauty-related promotions and Shopper 6 using electronics-related promotions to demonstrate personalization across different shopping interests.
5. Add an offer to the shopping cart and proceed to checkout. Complete the simulated purchase and review the order confirmation.
6. Return to For You to verify that the purchased promotion is excluded from subsequent recommendations.
7. Navigate to Profile to review saved offers, purchase history and recorded interactions stored in SQLite.
8. Use Reset demo to clear the selected shopper's demonstration activity without affecting the original historical datasets or trained model.
9. 
## Scope and implementation

All promotions, shopper profiles, interactions and transactions are synthetic. Product photographs are AI-generated illustrations and do not represent official retailer merchandise or store photography.

The application simulates the retail shopping experience, including browsing promotions, saving offers, adding offers to a cart and completing simulated purchases. Real inventory, authentication, payment processing, shipping and order fulfillment are outside the scope of this prototype.

The recommendation system combines a history-aware PyTorch neural model with session-aware adaptive ranking. Shopper interactions and simulated purchases are recorded in SQLite through FastAPI and used to update subsequent recommendations without retraining the neural network.

All images are stored and served locally. Each of the 50 retail stores has a distinct representative image, while promotion images are selected according to their respective product categories. See IMAGE_SOURCES.md for further details