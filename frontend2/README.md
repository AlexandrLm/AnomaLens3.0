# AnomaLens Frontend

This is the frontend for the AnomaLens anomaly detection system.

## Technologies

- React + TypeScript
- Ant Design - UI component library
- Vite - build tool
- React Router Dom - routing

## Project structure

```
src/
  ├── assets/       # Static resources (images, etc.)
  ├── components/   # React components
  │   ├── common/   # Shared components
  │   └── specific/ # Feature-specific components
  ├── hooks/        # Custom React hooks
  ├── layouts/      # Layout components
  ├── pages/        # Page components
  ├── services/     # API services
  ├── types/        # TypeScript types and interfaces
  └── utils/        # Helper functions
```

## Main pages

### Anomalies page (AnomaliesPage)

Page for viewing and managing detected anomalies:

- Paginated list of anomalies
- Filtering by date, score and detector type
- Anomaly details
- Deleting anomalies
- Explanations from an LLM (language model)
- Manual creation of anomalies (for development)

### Dashboard

Home page with an overview of statistics and key metrics.

### Multilevel System

Pages for working with the multi-level anomaly detection system:
- System status
- Configuration
- Training all models
- Detecting all anomalies

### Single Model

Pages for working with individual models:
- Model training
- Anomaly detection

## Running the project

```bash
# Install dependencies
npm install

# Start in development mode
npm run dev

# Production build
npm run build
```

## Notes

When adding new components and pages, follow the existing styles and patterns. Use the services in the `services/` directory to work with the API.
