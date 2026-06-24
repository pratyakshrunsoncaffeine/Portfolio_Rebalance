# Portfolio Rebal India

This folder is a clean upload bundle for a public GitHub repository built from the sector allocation research project.

## Recommended repo contents
- `README.md`: project overview, methodology, limitations, and usage notes
- `port_rebal_india.ipynb`: core research notebook
- `Institutional_Grade_Sector_ETF_Portfolio_Allocation_and_Dynamic_Rebalancing_Framework_India.pdf`: paper-style documentation
- `Institutional_Grade_Sector_ETF_Portfolio_Allocation_and_Dynamic_Rebalancing_Framework_India.tex`: LaTeX source for the paper
- `LINKEDIN_POST_DRAFT.md`: short launch post draft
- `data/`: selected figures used in the paper

## What this project is
This is a passion project to understand sector allocation, model blending, and signal construction in an India-focused ETF setting. It should be read as a research and signal-generation framework, not as a production promise of returns.

## Core idea
The notebook combines:
- data-quality filtering
- conservative return and covariance estimation
- multiple portfolio sleeves (MVO, Black-Litterman, ERC, HRP, Equal Weight)
- a dynamic signal and rebalance layer
- transaction-cost-aware evaluation

The end product is an assembly portfolio that explores how sectoral signals and model diversification can produce a coherent allocation process.

## Key limitations
- limited sample length
- constrained ETF history for some sectors
- simplified transaction-cost assumptions
- incomplete macro/yield coverage
- research notebook, not production infrastructure

## Suggested publishing order
1. Publish the GitHub repository first.
2. Upload the paper PDF into the repository.
3. Add the LinkedIn post with the repo link and paper link/reference.

This order is better because the post can point readers to something durable and inspectable immediately.
