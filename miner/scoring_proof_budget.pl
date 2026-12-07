'recommendation-proof-budget-exceeded'(_) :-
    throw(error(resource_error(recommendation_proof_budget),
                context(recommendation_proof_budget, 'Proof-node limit reached'))).
