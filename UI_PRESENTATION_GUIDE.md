# Square One Deals — Application Demonstration Guide

The retail shopping application integrates a React frontend, FastAPI backend, history-aware PyTorch recommendation model, session-aware adaptive ranking, and SQLite interaction storage.

## Run Locally Using Docker Desktop

Open Docker Desktop and execute the following commands from the project root:

```powershell
docker build -t square-one-deals:adaptive .
docker run -d --name square-one-adaptive -p 8083:8000 -v square-one-adaptive-data:/data square-one-deals:adaptive
```

Open http://localhost:8083.

## Presentation Walkthrough

1. Navigate to Profile and select Shopper 1 and August 21, 2026.
2. Open For You to display the initial personalized recommendations based on historical shopper interactions.
3. Browse, view, and save footwear-related promotions. Return to For You to observe the updated recommendation rankings.
4. Repeat the process for Shopper 3 using beauty-related promotions and Shopper 6 using electronics-related promotions.
5. Add selected promotions to the shopping cart and proceed to checkout.
6. Complete the simulated purchase and review the order confirmation.
7. Return to For You to verify that purchased promotions are excluded from subsequent recommendations.
8. Navigate to Profile to review saved offers, recorded interactions, and purchase history.

## Recommendation System

The system combines a trained history-aware neural network with session-aware adaptive ranking to personalize up to 10 active promotions for each shopper.

Shopper interactions are assigned different engagement weights:

- Click (View Offer): 1
- Save: 2
- Purchase: 3

Recent interactions influence subsequent recommendation rankings without retraining the neural network.

## Backend Integration

FastAPI handles recommendation requests, interaction tracking, checkout, and order history.

SQLite stores newly recorded shopper interactions and simulated purchase transactions. Checkout validates selected promotions and records the order and corresponding purchase events within a single database transaction.

Interactions, saved offers, carts, and orders are scoped to the selected shopper and demonstration date.

## Application Testing

The following functionality has been verified:

- Personalized recommendations across different shopper profiles.
- Recommendation ranking updates following new interactions.
- Promotion validity filtering.
- Saved offers and shopping cart functionality.
- Simulated checkout and order confirmation.
- Exclusion of purchased promotions from subsequent recommendations.
- SQLite data persistence.
- Shopper and demonstration-date isolation.
- Reset functionality.

## Reset Demonstration Activity

The Reset Demo functionality clears recorded demonstration interactions, saved offers, cart items, and purchase history for the selected shopper and date without modifying the original historical datasets or trained model.

## Limitations

All promotions, shopper profiles, interactions, and transactions are synthetic. The application demonstrates personalized retail recommendations and simulated shopping activities.

Real payment processing, authentication, inventory management, shipping, and order fulfillment are outside the scope of the prototype.