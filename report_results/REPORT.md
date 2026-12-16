# Report statistics

## Block A: every agent under every mechanism

### Core grid: mean and 95% CI over training seeds

| mechanism | agent | eps | start | seeds | welfare_healthy | welfare_healthy_ci95 | welfare_unhealthy | welfare_unhealthy_ci95 | welfare_all | welfare_all_ci95 | discard_risky | discard_risky_ci95 | congested | small_group_gains |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| batch10 | bandit | 0.100 | accept | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | bandit | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | bandit | 0.460 | accept | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | bandit | 0.460 | refuse | 10 | 0.796 | 0.005 | 0.456 | 0.003 | 0.627 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | best_response_q | 0.100 | accept | 10 | 0.760 | 0.032 | 0.404 | 0.037 | 0.583 | 0.035 | 0.260 | 0.188 | 0.300 | 0.000 |
| batch10 | best_response_q | 0.100 | refuse | 10 | 0.753 | 0.032 | 0.394 | 0.039 | 0.574 | 0.036 | 0.317 | 0.191 | 0.200 | 0.000 |
| batch10 | best_response_q | 0.460 | accept | 10 | 0.761 | 0.040 | 0.409 | 0.057 | 0.586 | 0.049 | 0.219 | 0.243 | 0.200 | 0.000 |
| batch10 | best_response_q | 0.460 | refuse | 10 | 0.761 | 0.040 | 0.409 | 0.057 | 0.586 | 0.049 | 0.219 | 0.243 | 0.200 | 0.000 |
| batch10 | tabular_q | 0.100 | accept | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | tabular_q | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | tabular_q | 0.460 | accept | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | tabular_q | 0.460 | refuse | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | value_network | 0.100 | accept | 10 | 0.798 | 0.007 | 0.456 | 0.004 | 0.627 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | value_network | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | value_network | 0.460 | accept | 10 | 0.798 | 0.007 | 0.456 | 0.004 | 0.627 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| batch10 | value_network | 0.460 | refuse | 10 | 0.801 | 0.000 | 0.453 | 0.000 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| fcfs | bandit | 0.100 | accept | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| fcfs | bandit | 0.100 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| fcfs | bandit | 0.460 | accept | 10 | 0.596 | 0.029 | 0.214 | 0.062 | 0.406 | 0.016 | 0.940 | 0.136 | 0.900 | 0.000 |
| fcfs | bandit | 0.460 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| fcfs | best_response_q | 0.100 | accept | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| fcfs | best_response_q | 0.100 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| fcfs | best_response_q | 0.460 | accept | 10 | 0.721 | 0.058 | 0.250 | 0.032 | 0.486 | 0.045 | 0.674 | 0.189 | 0.700 | 0.600 |
| fcfs | best_response_q | 0.460 | refuse | 10 | 0.700 | 0.068 | 0.236 | 0.037 | 0.469 | 0.053 | 0.702 | 0.230 | 0.600 | 0.500 |
| fcfs | tabular_q | 0.100 | accept | 10 | 0.801 | 0.000 | 0.288 | 0.000 | 0.546 | 0.000 | 0.348 | 0.001 | 0.000 | 1.000 |
| fcfs | tabular_q | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.288 | 0.000 | 0.546 | 0.000 | 0.348 | 0.000 | 0.000 | 1.000 |
| fcfs | tabular_q | 0.460 | accept | 10 | 0.801 | 0.000 | 0.302 | 0.000 | 0.553 | 0.000 | 0.085 | 0.008 | 0.000 | 1.000 |
| fcfs | tabular_q | 0.460 | refuse | 10 | 0.801 | 0.000 | 0.302 | 0.000 | 0.553 | 0.000 | 0.085 | 0.012 | 0.000 | 1.000 |
| fcfs | value_network | 0.100 | accept | 10 | 0.801 | 0.000 | 0.288 | 0.000 | 0.546 | 0.000 | 0.350 | 0.003 | 0.000 | 1.000 |
| fcfs | value_network | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.288 | 0.000 | 0.546 | 0.000 | 0.348 | 0.000 | 0.000 | 1.000 |
| fcfs | value_network | 0.460 | accept | 10 | 0.801 | 0.000 | 0.302 | 0.000 | 0.553 | 0.000 | 0.095 | 0.012 | 0.000 | 1.000 |
| fcfs | value_network | 0.460 | refuse | 10 | 0.801 | 0.000 | 0.302 | 0.000 | 0.553 | 0.000 | 0.099 | 0.017 | 0.000 | 1.000 |
| lottery_10 | bandit | 0.100 | accept | 10 | 0.801 | 0.000 | 0.462 | 0.000 | 0.632 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| lottery_10 | bandit | 0.100 | refuse | 10 | 0.764 | 0.000 | 0.495 | 0.000 | 0.630 | 0.000 | 0.002 | 0.000 | 0.000 | 0.000 |
| lottery_10 | bandit | 0.460 | accept | 10 | 0.801 | 0.000 | 0.462 | 0.000 | 0.632 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| lottery_10 | bandit | 0.460 | refuse | 10 | 0.760 | 0.005 | 0.498 | 0.004 | 0.630 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| lottery_10 | best_response_q | 0.100 | accept | 10 | 0.756 | 0.002 | 0.500 | 0.001 | 0.629 | 0.000 | 0.006 | 0.001 | 0.000 | 0.000 |
| lottery_10 | best_response_q | 0.100 | refuse | 10 | 0.756 | 0.001 | 0.500 | 0.001 | 0.629 | 0.000 | 0.006 | 0.001 | 0.000 | 0.000 |
| lottery_10 | best_response_q | 0.460 | accept | 10 | 0.756 | 0.002 | 0.501 | 0.001 | 0.629 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| lottery_10 | best_response_q | 0.460 | refuse | 10 | 0.756 | 0.001 | 0.502 | 0.001 | 0.629 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| lottery_10 | tabular_q | 0.100 | accept | 10 | 0.783 | 0.016 | 0.477 | 0.014 | 0.631 | 0.001 | 0.002 | 0.002 | 0.000 | 0.000 |
| lottery_10 | tabular_q | 0.100 | refuse | 10 | 0.783 | 0.017 | 0.477 | 0.014 | 0.631 | 0.001 | 0.002 | 0.002 | 0.000 | 0.000 |
| lottery_10 | tabular_q | 0.460 | accept | 10 | 0.783 | 0.016 | 0.477 | 0.015 | 0.631 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| lottery_10 | tabular_q | 0.460 | refuse | 10 | 0.783 | 0.016 | 0.478 | 0.015 | 0.631 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| lottery_10 | value_network | 0.100 | accept | 10 | 0.754 | 0.002 | 0.501 | 0.001 | 0.628 | 0.001 | 0.007 | 0.002 | 0.000 | 0.000 |
| lottery_10 | value_network | 0.100 | refuse | 10 | 0.754 | 0.002 | 0.501 | 0.001 | 0.628 | 0.001 | 0.007 | 0.002 | 0.000 | 0.000 |
| lottery_10 | value_network | 0.460 | accept | 10 | 0.754 | 0.001 | 0.502 | 0.001 | 0.629 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| lottery_10 | value_network | 0.460 | refuse | 10 | 0.754 | 0.002 | 0.502 | 0.001 | 0.629 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 |
| oracle | bandit | 0.100 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | bandit | 0.100 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| oracle | bandit | 0.460 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | bandit | 0.460 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| oracle | best_response_q | 0.100 | accept | 10 | 0.791 | 0.007 | 0.483 | 0.006 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | best_response_q | 0.100 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| oracle | best_response_q | 0.460 | accept | 10 | 0.796 | 0.005 | 0.479 | 0.004 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | best_response_q | 0.460 | refuse | 10 | 0.796 | 0.004 | 0.478 | 0.004 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | tabular_q | 0.100 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | tabular_q | 0.100 | refuse | 10 | 0.801 | 0.001 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | tabular_q | 0.460 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | tabular_q | 0.460 | refuse | 10 | 0.801 | 0.001 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | value_network | 0.100 | accept | 10 | 0.794 | 0.004 | 0.480 | 0.003 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | value_network | 0.100 | refuse | 10 | 0.794 | 0.002 | 0.479 | 0.002 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | value_network | 0.460 | accept | 10 | 0.794 | 0.004 | 0.480 | 0.003 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| oracle | value_network | 0.460 | refuse | 10 | 0.794 | 0.003 | 0.480 | 0.002 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | bandit | 0.100 | accept | 10 | 0.801 | 0.000 | 0.473 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | bandit | 0.100 | refuse | 10 | 0.799 | 0.003 | 0.474 | 0.003 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | bandit | 0.460 | accept | 10 | 0.801 | 0.000 | 0.473 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | bandit | 0.460 | refuse | 10 | 0.799 | 0.003 | 0.474 | 0.003 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | best_response_q | 0.100 | accept | 10 | 0.793 | 0.013 | 0.481 | 0.012 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.100 |
| pi | best_response_q | 0.100 | refuse | 10 | 0.793 | 0.013 | 0.481 | 0.012 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.100 |
| pi | best_response_q | 0.460 | accept | 10 | 0.793 | 0.013 | 0.481 | 0.012 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.100 |
| pi | best_response_q | 0.460 | refuse | 10 | 0.793 | 0.013 | 0.481 | 0.012 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.100 |
| pi | tabular_q | 0.100 | accept | 10 | 0.796 | 0.004 | 0.477 | 0.003 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | tabular_q | 0.100 | refuse | 10 | 0.797 | 0.003 | 0.476 | 0.003 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | tabular_q | 0.460 | accept | 10 | 0.794 | 0.004 | 0.478 | 0.003 | 0.637 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | tabular_q | 0.460 | refuse | 10 | 0.795 | 0.004 | 0.478 | 0.003 | 0.637 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | value_network | 0.100 | accept | 10 | 0.790 | 0.007 | 0.482 | 0.006 | 0.637 | 0.001 | 0.001 | 0.001 | 0.000 | 0.000 |
| pi | value_network | 0.100 | refuse | 10 | 0.782 | 0.006 | 0.489 | 0.005 | 0.636 | 0.001 | 0.002 | 0.001 | 0.000 | 0.000 |
| pi | value_network | 0.460 | accept | 10 | 0.789 | 0.008 | 0.483 | 0.007 | 0.637 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| pi | value_network | 0.460 | refuse | 10 | 0.784 | 0.008 | 0.487 | 0.007 | 0.636 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | bandit | 0.100 | accept | 10 | 0.785 | 0.009 | 0.489 | 0.009 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | bandit | 0.100 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| predictor | bandit | 0.460 | accept | 10 | 0.783 | 0.005 | 0.489 | 0.005 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | bandit | 0.460 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| predictor | best_response_q | 0.100 | accept | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| predictor | best_response_q | 0.100 | refuse | 10 | 0.609 | 0.000 | 0.187 | 0.000 | 0.399 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| predictor | best_response_q | 0.460 | accept | 10 | 0.774 | 0.002 | 0.497 | 0.002 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | best_response_q | 0.460 | refuse | 10 | 0.774 | 0.002 | 0.498 | 0.002 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | tabular_q | 0.100 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | tabular_q | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | tabular_q | 0.460 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | tabular_q | 0.460 | refuse | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | value_network | 0.100 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | value_network | 0.100 | refuse | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | value_network | 0.460 | accept | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| predictor | value_network | 0.460 | refuse | 10 | 0.801 | 0.000 | 0.474 | 0.000 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| random_order | bandit | 0.100 | accept | 10 | 0.706 | 0.000 | 0.554 | 0.000 | 0.630 | 0.000 | 0.006 | 0.000 | 0.000 | 0.000 |
| random_order | bandit | 0.100 | refuse | 10 | 0.706 | 0.000 | 0.554 | 0.000 | 0.630 | 0.000 | 0.006 | 0.000 | 0.000 | 0.000 |
| random_order | bandit | 0.460 | accept | 10 | 0.707 | 0.000 | 0.554 | 0.000 | 0.631 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| random_order | bandit | 0.460 | refuse | 10 | 0.707 | 0.000 | 0.554 | 0.000 | 0.631 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| random_order | best_response_q | 0.100 | accept | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.013 | 0.001 | 0.000 | 0.000 |
| random_order | best_response_q | 0.100 | refuse | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.013 | 0.001 | 0.000 | 0.000 |
| random_order | best_response_q | 0.460 | accept | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.014 | 0.002 | 0.000 | 0.000 |
| random_order | best_response_q | 0.460 | refuse | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.014 | 0.002 | 0.000 | 0.000 |
| random_order | tabular_q | 0.100 | accept | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.014 | 0.001 | 0.000 | 0.000 |
| random_order | tabular_q | 0.100 | refuse | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.014 | 0.001 | 0.000 | 0.000 |
| random_order | tabular_q | 0.460 | accept | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.014 | 0.001 | 0.000 | 0.000 |
| random_order | tabular_q | 0.460 | refuse | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.014 | 0.001 | 0.000 | 0.000 |
| random_order | value_network | 0.100 | accept | 10 | 0.703 | 0.001 | 0.553 | 0.001 | 0.628 | 0.001 | 0.015 | 0.004 | 0.000 | 0.000 |
| random_order | value_network | 0.100 | refuse | 10 | 0.704 | 0.001 | 0.553 | 0.001 | 0.629 | 0.001 | 0.013 | 0.003 | 0.000 | 0.000 |
| random_order | value_network | 0.460 | accept | 10 | 0.704 | 0.000 | 0.553 | 0.000 | 0.629 | 0.000 | 0.013 | 0.002 | 0.000 | 0.000 |
| random_order | value_network | 0.460 | refuse | 10 | 0.704 | 0.001 | 0.553 | 0.000 | 0.629 | 0.000 | 0.013 | 0.003 | 0.000 | 0.000 |

### Welfare gain over FCFS, paired over seeds (Wilcoxon)

| agent | eps | start | mechanism | seeds | gain | gain_ci95 | wilcoxon_p |
|---|---|---|---|---|---|---|---|
| bandit | 0.100 | accept | batch10 | 10 | 0.229 | 0.000 | 0.002 |
| bandit | 0.100 | accept | lottery_10 | 10 | 0.233 | 0.000 | 0.002 |
| bandit | 0.100 | accept | oracle | 10 | 0.239 | 0.000 | 0.002 |
| bandit | 0.100 | accept | pi | 10 | 0.239 | 0.000 | 0.002 |
| bandit | 0.100 | accept | predictor | 10 | 0.239 | 0.000 | 0.002 |
| bandit | 0.100 | accept | random_order | 10 | 0.231 | 0.000 | 0.002 |
| bandit | 0.100 | refuse | batch10 | 10 | 0.229 | 0.000 | 0.002 |
| bandit | 0.100 | refuse | lottery_10 | 10 | 0.231 | 0.000 | 0.002 |
| bandit | 0.100 | refuse | oracle | 10 | 0.000 | 0.000 | 1.000 |
| bandit | 0.100 | refuse | pi | 10 | 0.239 | 0.000 | 0.002 |
| bandit | 0.100 | refuse | predictor | 10 | 0.000 | 0.000 | 1.000 |
| bandit | 0.100 | refuse | random_order | 10 | 0.231 | 0.000 | 0.002 |
| bandit | 0.460 | accept | batch10 | 10 | 0.222 | 0.016 | 0.002 |
| bandit | 0.460 | accept | lottery_10 | 10 | 0.226 | 0.016 | 0.002 |
| bandit | 0.460 | accept | oracle | 10 | 0.232 | 0.016 | 0.002 |
| bandit | 0.460 | accept | pi | 10 | 0.232 | 0.016 | 0.002 |
| bandit | 0.460 | accept | predictor | 10 | 0.231 | 0.016 | 0.002 |
| bandit | 0.460 | accept | random_order | 10 | 0.225 | 0.016 | 0.002 |
| bandit | 0.460 | refuse | batch10 | 10 | 0.228 | 0.001 | 0.002 |
| bandit | 0.460 | refuse | lottery_10 | 10 | 0.231 | 0.001 | 0.002 |
| bandit | 0.460 | refuse | oracle | 10 | 0.000 | 0.000 | 1.000 |
| bandit | 0.460 | refuse | pi | 10 | 0.239 | 0.000 | 0.002 |
| bandit | 0.460 | refuse | predictor | 10 | 0.000 | 0.000 | 1.000 |
| bandit | 0.460 | refuse | random_order | 10 | 0.232 | 0.000 | 0.002 |
| best_response_q | 0.100 | accept | batch10 | 10 | 0.184 | 0.035 | 0.002 |
| best_response_q | 0.100 | accept | lottery_10 | 10 | 0.230 | 0.000 | 0.002 |
| best_response_q | 0.100 | accept | oracle | 10 | 0.239 | 0.000 | 0.002 |
| best_response_q | 0.100 | accept | pi | 10 | 0.239 | 0.000 | 0.002 |
| best_response_q | 0.100 | accept | predictor | 10 | 0.000 | 0.000 | 1.000 |
| best_response_q | 0.100 | accept | random_order | 10 | 0.230 | 0.000 | 0.002 |
| best_response_q | 0.100 | refuse | batch10 | 10 | 0.176 | 0.036 | 0.002 |
| best_response_q | 0.100 | refuse | lottery_10 | 10 | 0.230 | 0.000 | 0.002 |
| best_response_q | 0.100 | refuse | oracle | 10 | 0.000 | 0.000 | 1.000 |
| best_response_q | 0.100 | refuse | pi | 10 | 0.239 | 0.000 | 0.002 |
| best_response_q | 0.100 | refuse | predictor | 10 | 0.000 | 0.000 | 1.000 |
| best_response_q | 0.100 | refuse | random_order | 10 | 0.230 | 0.000 | 0.002 |
| best_response_q | 0.460 | accept | batch10 | 10 | 0.100 | 0.057 | 0.002 |
| best_response_q | 0.460 | accept | lottery_10 | 10 | 0.143 | 0.044 | 0.002 |
| best_response_q | 0.460 | accept | oracle | 10 | 0.152 | 0.045 | 0.002 |
| best_response_q | 0.460 | accept | pi | 10 | 0.151 | 0.045 | 0.002 |
| best_response_q | 0.460 | accept | predictor | 10 | 0.150 | 0.045 | 0.002 |
| best_response_q | 0.460 | accept | random_order | 10 | 0.142 | 0.045 | 0.002 |
| best_response_q | 0.460 | refuse | batch10 | 10 | 0.116 | 0.056 | 0.002 |
| best_response_q | 0.460 | refuse | lottery_10 | 10 | 0.160 | 0.053 | 0.002 |
| best_response_q | 0.460 | refuse | oracle | 10 | 0.169 | 0.053 | 0.002 |
| best_response_q | 0.460 | refuse | pi | 10 | 0.168 | 0.053 | 0.002 |
| best_response_q | 0.460 | refuse | predictor | 10 | 0.167 | 0.053 | 0.002 |
| best_response_q | 0.460 | refuse | random_order | 10 | 0.159 | 0.053 | 0.002 |
| tabular_q | 0.100 | accept | batch10 | 10 | 0.082 | 0.000 | 0.002 |
| tabular_q | 0.100 | accept | lottery_10 | 10 | 0.085 | 0.001 | 0.002 |
| tabular_q | 0.100 | accept | oracle | 10 | 0.092 | 0.000 | 0.002 |
| tabular_q | 0.100 | accept | pi | 10 | 0.091 | 0.000 | 0.002 |
| tabular_q | 0.100 | accept | predictor | 10 | 0.092 | 0.000 | 0.002 |
| tabular_q | 0.100 | accept | random_order | 10 | 0.083 | 0.000 | 0.002 |
| tabular_q | 0.100 | refuse | batch10 | 10 | 0.082 | 0.000 | 0.002 |
| tabular_q | 0.100 | refuse | lottery_10 | 10 | 0.085 | 0.001 | 0.002 |
| tabular_q | 0.100 | refuse | oracle | 10 | 0.092 | 0.000 | 0.002 |
| tabular_q | 0.100 | refuse | pi | 10 | 0.091 | 0.000 | 0.002 |
| tabular_q | 0.100 | refuse | predictor | 10 | 0.092 | 0.000 | 0.002 |
| tabular_q | 0.100 | refuse | random_order | 10 | 0.083 | 0.000 | 0.002 |
| tabular_q | 0.460 | accept | batch10 | 10 | 0.075 | 0.000 | 0.002 |
| tabular_q | 0.460 | accept | lottery_10 | 10 | 0.078 | 0.001 | 0.002 |
| tabular_q | 0.460 | accept | oracle | 10 | 0.085 | 0.000 | 0.002 |
| tabular_q | 0.460 | accept | pi | 10 | 0.084 | 0.001 | 0.002 |
| tabular_q | 0.460 | accept | predictor | 10 | 0.085 | 0.000 | 0.002 |
| tabular_q | 0.460 | accept | random_order | 10 | 0.076 | 0.000 | 0.002 |
| tabular_q | 0.460 | refuse | batch10 | 10 | 0.075 | 0.000 | 0.002 |
| tabular_q | 0.460 | refuse | lottery_10 | 10 | 0.078 | 0.001 | 0.002 |
| tabular_q | 0.460 | refuse | oracle | 10 | 0.085 | 0.000 | 0.002 |
| tabular_q | 0.460 | refuse | pi | 10 | 0.084 | 0.001 | 0.002 |
| tabular_q | 0.460 | refuse | predictor | 10 | 0.085 | 0.000 | 0.002 |
| tabular_q | 0.460 | refuse | random_order | 10 | 0.076 | 0.000 | 0.002 |
| value_network | 0.100 | accept | batch10 | 10 | 0.082 | 0.001 | 0.002 |
| value_network | 0.100 | accept | lottery_10 | 10 | 0.082 | 0.001 | 0.002 |
| value_network | 0.100 | accept | oracle | 10 | 0.092 | 0.000 | 0.002 |
| value_network | 0.100 | accept | pi | 10 | 0.091 | 0.001 | 0.002 |
| value_network | 0.100 | accept | predictor | 10 | 0.092 | 0.000 | 0.002 |
| value_network | 0.100 | accept | random_order | 10 | 0.083 | 0.001 | 0.002 |
| value_network | 0.100 | refuse | batch10 | 10 | 0.082 | 0.000 | 0.002 |
| value_network | 0.100 | refuse | lottery_10 | 10 | 0.082 | 0.001 | 0.002 |
| value_network | 0.100 | refuse | oracle | 10 | 0.092 | 0.000 | 0.002 |
| value_network | 0.100 | refuse | pi | 10 | 0.090 | 0.001 | 0.002 |
| value_network | 0.100 | refuse | predictor | 10 | 0.092 | 0.000 | 0.002 |
| value_network | 0.100 | refuse | random_order | 10 | 0.083 | 0.001 | 0.002 |
| value_network | 0.460 | accept | batch10 | 10 | 0.074 | 0.001 | 0.002 |
| value_network | 0.460 | accept | lottery_10 | 10 | 0.076 | 0.000 | 0.002 |
| value_network | 0.460 | accept | oracle | 10 | 0.085 | 0.000 | 0.002 |
| value_network | 0.460 | accept | pi | 10 | 0.084 | 0.001 | 0.002 |
| value_network | 0.460 | accept | predictor | 10 | 0.085 | 0.000 | 0.002 |
| value_network | 0.460 | accept | random_order | 10 | 0.076 | 0.000 | 0.002 |
| value_network | 0.460 | refuse | batch10 | 10 | 0.075 | 0.000 | 0.002 |
| value_network | 0.460 | refuse | lottery_10 | 10 | 0.076 | 0.000 | 0.002 |
| value_network | 0.460 | refuse | oracle | 10 | 0.085 | 0.000 | 0.002 |
| value_network | 0.460 | refuse | pi | 10 | 0.083 | 0.001 | 0.002 |
| value_network | 0.460 | refuse | predictor | 10 | 0.085 | 0.000 | 0.002 |
| value_network | 0.460 | refuse | random_order | 10 | 0.076 | 0.000 | 0.002 |

### Agent dependence: spread of welfare over the 4 agents

| mechanism | eps | start | agents | best_agent | worst_agent | spread | kruskal_p |
|---|---|---|---|---|---|---|---|
| oracle | 0.100 | accept | 4 | bandit | best_response_q | 0.001 | 0.000 |
| pi | 0.100 | accept | 4 | bandit | value_network | 0.001 | 0.000 |
| random_order | 0.100 | accept | 4 | bandit | value_network | 0.002 | 0.000 |
| lottery_10 | 0.100 | accept | 4 | bandit | value_network | 0.004 | 0.000 |
| batch10 | 0.100 | accept | 4 | tabular_q | best_response_q | 0.045 | 0.000 |
| fcfs | 0.100 | accept | 4 | tabular_q | best_response_q | 0.147 | 0.000 |
| predictor | 0.100 | accept | 4 | tabular_q | best_response_q | 0.240 | 0.000 |
| random_order | 0.100 | refuse | 4 | bandit | tabular_q | 0.002 | 0.000 |
| pi | 0.100 | refuse | 4 | bandit | value_network | 0.002 | 0.000 |
| lottery_10 | 0.100 | refuse | 4 | tabular_q | value_network | 0.003 | 0.000 |
| batch10 | 0.100 | refuse | 4 | tabular_q | best_response_q | 0.054 | 0.000 |
| fcfs | 0.100 | refuse | 4 | value_network | bandit | 0.147 | 0.000 |
| oracle | 0.100 | refuse | 4 | tabular_q | bandit | 0.239 | 0.000 |
| predictor | 0.100 | refuse | 4 | tabular_q | bandit | 0.240 | 0.000 |
| oracle | 0.460 | accept | 4 | bandit | value_network | 0.001 | 0.002 |
| pi | 0.460 | accept | 4 | bandit | value_network | 0.001 | 0.066 |
| predictor | 0.460 | accept | 4 | tabular_q | best_response_q | 0.002 | 0.000 |
| random_order | 0.460 | accept | 4 | bandit | best_response_q | 0.002 | 0.000 |
| lottery_10 | 0.460 | accept | 4 | bandit | value_network | 0.003 | 0.000 |
| batch10 | 0.460 | accept | 4 | tabular_q | best_response_q | 0.042 | 0.000 |
| fcfs | 0.460 | accept | 4 | value_network | bandit | 0.147 | 0.000 |
| pi | 0.460 | refuse | 4 | bandit | value_network | 0.001 | 0.001 |
| lottery_10 | 0.460 | refuse | 4 | tabular_q | value_network | 0.002 | 0.002 |
| random_order | 0.460 | refuse | 4 | bandit | best_response_q | 0.002 | 0.000 |
| batch10 | 0.460 | refuse | 4 | tabular_q | best_response_q | 0.042 | 0.000 |
| fcfs | 0.460 | refuse | 4 | tabular_q | bandit | 0.154 | 0.000 |
| oracle | 0.460 | refuse | 4 | tabular_q | bandit | 0.239 | 0.000 |
| predictor | 0.460 | refuse | 4 | tabular_q | bandit | 0.240 | 0.000 |

### Learners against Bellman's best reply: small group, whole type, agreement (mean over seeds; significant: mean - 95% CI > 0)

| mechanism | agent | eps | start | seeds | group_healthy | group_healthy_significant_seeds | whole_type_healthy | agreement_healthy | group_unhealthy | group_unhealthy_significant_seeds | whole_type_unhealthy | agreement_unhealthy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| batch10 | bandit | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.438 |
| batch10 | bandit | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.438 |
| batch10 | bandit | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.438 |
| batch10 | bandit | 0.460 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.014 | 0 | 0.019 | 0.579 |
| batch10 | best_response_q | 0.100 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.001 | 0 | 0.059 | 0.956 |
| batch10 | best_response_q | 0.100 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.000 | 0 | 0.067 | 0.955 |
| batch10 | best_response_q | 0.460 | accept | 10 | -0.021 | 0 | 0.000 | 1.000 | 0.002 | 0 | 0.056 | 0.901 |
| batch10 | best_response_q | 0.460 | refuse | 10 | -0.021 | 0 | 0.000 | 1.000 | 0.001 | 0 | 0.056 | 0.901 |
| batch10 | tabular_q | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.453 |
| batch10 | tabular_q | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.463 |
| batch10 | tabular_q | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.453 |
| batch10 | tabular_q | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.463 |
| batch10 | value_network | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.019 | 0.550 |
| batch10 | value_network | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.459 |
| batch10 | value_network | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.019 | 0.550 |
| batch10 | value_network | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.013 | 0 | 0.022 | 0.459 |
| fcfs | bandit | 0.100 | accept | 10 | -0.004 | 0 | -0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| fcfs | bandit | 0.100 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| fcfs | bandit | 0.460 | accept | 10 | 0.017 | 0 | 0.013 | 0.999 | 0.002 | 0 | 0.101 | 0.999 |
| fcfs | bandit | 0.460 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.116 | 1.000 |
| fcfs | best_response_q | 0.100 | accept | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| fcfs | best_response_q | 0.100 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| fcfs | best_response_q | 0.460 | accept | 10 | -0.019 | 0 | 0.000 | 1.000 | 0.055 | 6 | 0.000 | 0.983 |
| fcfs | best_response_q | 0.460 | refuse | 10 | -0.016 | 0 | 0.000 | 1.000 | 0.061 | 5 | 0.013 | 0.987 |
| fcfs | tabular_q | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.159 | 10 | -0.102 | 0.113 |
| fcfs | tabular_q | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.159 | 10 | -0.102 | 0.086 |
| fcfs | tabular_q | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.149 | 10 | -0.116 | 0.578 |
| fcfs | tabular_q | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.148 | 10 | -0.116 | 0.552 |
| fcfs | value_network | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.160 | 10 | -0.101 | 0.185 |
| fcfs | value_network | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.159 | 10 | -0.102 | 0.066 |
| fcfs | value_network | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.149 | 10 | -0.116 | 0.576 |
| fcfs | value_network | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.149 | 10 | -0.116 | 0.573 |
| lottery_10 | bandit | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.019 | 0 | 0.043 | 0.698 |
| lottery_10 | bandit | 0.100 | refuse | 10 | -0.020 | 0 | 0.000 | 1.000 | 0.005 | 0 | 0.006 | 0.963 |
| lottery_10 | bandit | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | 0.019 | 0 | 0.047 | 0.698 |
| lottery_10 | bandit | 0.460 | refuse | 10 | -0.019 | 0 | 0.000 | 1.000 | 0.005 | 0 | 0.003 | 0.953 |
| lottery_10 | best_response_q | 0.100 | accept | 10 | -0.022 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.000 | 0.988 |
| lottery_10 | best_response_q | 0.100 | refuse | 10 | -0.022 | 0 | 0.000 | 1.000 | 0.008 | 0 | -0.000 | 0.989 |
| lottery_10 | best_response_q | 0.460 | accept | 10 | -0.022 | 0 | 0.000 | 1.000 | 0.007 | 0 | -0.000 | 0.987 |
| lottery_10 | best_response_q | 0.460 | refuse | 10 | -0.022 | 0 | 0.000 | 1.000 | 0.007 | 0 | -0.001 | 0.988 |
| lottery_10 | tabular_q | 0.100 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.014 | 0 | 0.026 | 0.816 |
| lottery_10 | tabular_q | 0.100 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.015 | 0 | 0.026 | 0.815 |
| lottery_10 | tabular_q | 0.460 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.014 | 0 | 0.028 | 0.816 |
| lottery_10 | tabular_q | 0.460 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.015 | 0 | 0.028 | 0.816 |
| lottery_10 | value_network | 0.100 | accept | 10 | -0.021 | 0 | 0.000 | 1.000 | 0.007 | 0 | -0.001 | 0.985 |
| lottery_10 | value_network | 0.100 | refuse | 10 | -0.021 | 0 | 0.000 | 1.000 | 0.007 | 0 | -0.002 | 0.985 |
| lottery_10 | value_network | 0.460 | accept | 10 | -0.021 | 0 | 0.000 | 1.000 | 0.007 | 0 | -0.002 | 0.984 |
| lottery_10 | value_network | 0.460 | refuse | 10 | -0.021 | 0 | 0.000 | 1.000 | 0.006 | 0 | -0.002 | 0.984 |
| oracle | bandit | 0.100 | accept | 10 | -0.024 | 0 | -0.000 | 0.000 | -0.004 | 0 | 0.000 | 1.000 |
| oracle | bandit | 0.100 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.406 | 10 | 0.288 | 1.000 |
| oracle | bandit | 0.460 | accept | 10 | -0.024 | 0 | -0.000 | 0.000 | -0.004 | 0 | 0.000 | 1.000 |
| oracle | bandit | 0.460 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.406 | 10 | 0.288 | 1.000 |
| oracle | best_response_q | 0.100 | accept | 10 | -0.022 | 0 | 0.000 | nan | -0.003 | 0 | -0.008 | 1.000 |
| oracle | best_response_q | 0.100 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.406 | 10 | 0.288 | 1.000 |
| oracle | best_response_q | 0.460 | accept | 10 | -0.023 | 0 | 0.000 | nan | -0.003 | 0 | -0.004 | 1.000 |
| oracle | best_response_q | 0.460 | refuse | 10 | -0.023 | 0 | 0.000 | nan | -0.004 | 0 | -0.003 | 1.000 |
| oracle | tabular_q | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| oracle | tabular_q | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | -0.000 | 1.000 |
| oracle | tabular_q | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| oracle | tabular_q | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | -0.000 | 1.000 |
| oracle | value_network | 0.100 | accept | 10 | -0.023 | 0 | 0.000 | nan | -0.004 | 0 | -0.004 | 0.997 |
| oracle | value_network | 0.100 | refuse | 10 | -0.023 | 0 | 0.000 | nan | -0.004 | 0 | -0.003 | 0.988 |
| oracle | value_network | 0.460 | accept | 10 | -0.023 | 0 | 0.000 | nan | -0.004 | 0 | -0.004 | 0.997 |
| oracle | value_network | 0.460 | refuse | 10 | -0.023 | 0 | 0.000 | nan | -0.004 | 0 | -0.003 | 0.979 |
| pi | bandit | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.000 | 0 | 0.014 | 0.880 |
| pi | bandit | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.011 | 0.890 |
| pi | bandit | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.000 | 0 | 0.024 | 0.880 |
| pi | bandit | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.021 | 0.890 |
| pi | best_response_q | 0.100 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.003 | 1 | 0.003 | 0.887 |
| pi | best_response_q | 0.100 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.003 | 1 | 0.003 | 0.887 |
| pi | best_response_q | 0.460 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.003 | 1 | 0.012 | 0.887 |
| pi | best_response_q | 0.460 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | 0.003 | 1 | 0.012 | 0.887 |
| pi | tabular_q | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.007 | 0.928 |
| pi | tabular_q | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.008 | 0.926 |
| pi | tabular_q | 0.460 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.003 | 0 | 0.016 | 0.924 |
| pi | tabular_q | 0.460 | refuse | 10 | -0.022 | 0 | 0.000 | 1.000 | -0.003 | 0 | 0.016 | 0.925 |
| pi | value_network | 0.100 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.002 | 0 | -0.001 | 0.944 |
| pi | value_network | 0.100 | refuse | 10 | -0.020 | 0 | 0.000 | 1.000 | -0.003 | 0 | -0.012 | 0.957 |
| pi | value_network | 0.460 | accept | 10 | -0.022 | 0 | 0.000 | 1.000 | -0.002 | 0 | 0.007 | 0.943 |
| pi | value_network | 0.460 | refuse | 10 | -0.021 | 0 | 0.000 | 1.000 | -0.003 | 0 | 0.000 | 0.963 |
| predictor | bandit | 0.100 | accept | 10 | -0.022 | 0 | 0.000 | 1.000 | -0.004 | 0 | -0.000 | 0.992 |
| predictor | bandit | 0.100 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| predictor | bandit | 0.460 | accept | 10 | -0.021 | 0 | 0.000 | 1.000 | -0.004 | 0 | 0.000 | 1.000 |
| predictor | bandit | 0.460 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.116 | 1.000 |
| predictor | best_response_q | 0.100 | accept | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| predictor | best_response_q | 0.100 | refuse | 10 | -0.004 | 0 | 0.000 | 1.000 | 0.007 | 0 | 0.102 | 1.000 |
| predictor | best_response_q | 0.460 | accept | 10 | -0.021 | 0 | 0.000 | nan | -0.005 | 0 | 0.000 | 1.000 |
| predictor | best_response_q | 0.460 | refuse | 10 | -0.021 | 0 | 0.000 | nan | -0.006 | 0 | 0.000 | 1.000 |
| predictor | tabular_q | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | tabular_q | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | tabular_q | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | tabular_q | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | value_network | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | value_network | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | value_network | 0.460 | accept | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| predictor | value_network | 0.460 | refuse | 10 | -0.024 | 0 | 0.000 | nan | -0.004 | 0 | 0.000 | 1.000 |
| random_order | bandit | 0.100 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.001 | 0 | -0.001 | 0.985 |
| random_order | bandit | 0.100 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.001 | 0 | -0.001 | 0.982 |
| random_order | bandit | 0.460 | accept | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.001 | 0 | -0.002 | 0.972 |
| random_order | bandit | 0.460 | refuse | 10 | -0.023 | 0 | 0.000 | 1.000 | -0.000 | 0 | -0.002 | 0.959 |
| random_order | best_response_q | 0.100 | accept | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.000 | 0.984 |
| random_order | best_response_q | 0.100 | refuse | 10 | -0.024 | 0 | 0.000 | 1.000 | -0.002 | 0 | -0.000 | 0.986 |
| random_order | best_response_q | 0.460 | accept | 10 | -0.025 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.000 | 0.992 |
| random_order | best_response_q | 0.460 | refuse | 10 | -0.025 | 0 | 0.001 | 1.000 | -0.002 | 0 | 0.000 | 0.992 |
| random_order | tabular_q | 0.100 | accept | 10 | -0.026 | 0 | 0.001 | 1.000 | -0.001 | 0 | 0.000 | 0.996 |
| random_order | tabular_q | 0.100 | refuse | 10 | -0.026 | 0 | 0.001 | 1.000 | -0.001 | 0 | 0.000 | 0.996 |
| random_order | tabular_q | 0.460 | accept | 10 | -0.026 | 0 | 0.001 | 1.000 | -0.001 | 0 | 0.000 | 0.997 |
| random_order | tabular_q | 0.460 | refuse | 10 | -0.026 | 0 | 0.001 | 1.000 | -0.001 | 0 | 0.000 | 0.997 |
| random_order | value_network | 0.100 | accept | 10 | -0.025 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.000 | 0.990 |
| random_order | value_network | 0.100 | refuse | 10 | -0.025 | 0 | 0.000 | 1.000 | -0.001 | 0 | 0.000 | 0.992 |
| random_order | value_network | 0.460 | accept | 10 | -0.025 | 0 | 0.000 | 1.000 | -0.001 | 0 | -0.000 | 0.995 |
| random_order | value_network | 0.460 | refuse | 10 | -0.025 | 0 | 0.000 | 1.000 | -0.001 | 0 | -0.000 | 0.994 |

### Waits (years) by type and kidney type, share transplanted, CIT (hours) and quality of transplanted risky kidneys

| mechanism | agent | eps | start | welfare_healthy | welfare_unhealthy | wait_healthy_safe | wait_healthy_risky | wait_unhealthy_safe | wait_unhealthy_risky | share_transplanted_healthy | share_transplanted_unhealthy | cit_safe_mean | cit_risky_mean | cit_transplanted_mean | cit_transplanted_q90 | kappa_risky |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| batch10 | bandit | 0.100 | accept | 0.801 | 0.453 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 21.478 | 15.715 | 23.500 | 0.955 |
| batch10 | bandit | 0.100 | refuse | 0.801 | 0.453 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 21.478 | 15.715 | 23.500 | 0.955 |
| batch10 | bandit | 0.460 | accept | 0.801 | 0.453 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 21.478 | 15.715 | 23.500 | 0.955 |
| batch10 | bandit | 0.460 | refuse | 0.796 | 0.456 | 1.563 | nan | 1.594 | 0.441 | 0.796 | 0.794 | 10.000 | 22.050 | 15.999 | 23.830 | 0.953 |
| batch10 | best_response_q | 0.100 | accept | 0.760 | 0.404 | 1.931 | nan | 2.334 | 0.411 | 0.760 | 0.668 | 10.000 | 22.998 | 14.709 | 21.510 | 0.949 |
| batch10 | best_response_q | 0.100 | refuse | 0.753 | 0.394 | 2.001 | nan | 2.429 | 0.399 | 0.753 | 0.642 | 10.000 | 23.279 | 14.391 | 21.360 | 0.948 |
| batch10 | best_response_q | 0.460 | accept | 0.761 | 0.409 | 1.901 | nan | 1.959 | 0.407 | 0.761 | 0.682 | 10.000 | 22.988 | 14.859 | 21.440 | 0.949 |
| batch10 | best_response_q | 0.460 | refuse | 0.761 | 0.409 | 1.902 | nan | 1.960 | 0.406 | 0.761 | 0.682 | 10.000 | 23.007 | 14.863 | 21.440 | 0.949 |
| batch10 | tabular_q | 0.100 | accept | 0.801 | 0.453 | 1.530 | nan | nan | 0.457 | 0.801 | 0.790 | 10.000 | 21.477 | 15.714 | 23.480 | 0.955 |
| batch10 | tabular_q | 0.100 | refuse | 0.801 | 0.453 | 1.530 | nan | nan | 0.457 | 0.801 | 0.790 | 10.000 | 21.478 | 15.714 | 23.470 | 0.955 |
| batch10 | tabular_q | 0.460 | accept | 0.801 | 0.453 | 1.530 | nan | nan | 0.457 | 0.801 | 0.790 | 10.000 | 21.477 | 15.714 | 23.480 | 0.955 |
| batch10 | tabular_q | 0.460 | refuse | 0.801 | 0.453 | 1.530 | nan | nan | 0.457 | 0.801 | 0.790 | 10.000 | 21.478 | 15.714 | 23.470 | 0.955 |
| batch10 | value_network | 0.100 | accept | 0.798 | 0.456 | 1.555 | nan | 1.673 | 0.442 | 0.798 | 0.793 | 10.000 | 21.976 | 15.962 | 23.890 | 0.953 |
| batch10 | value_network | 0.100 | refuse | 0.801 | 0.453 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 21.478 | 15.715 | 23.500 | 0.955 |
| batch10 | value_network | 0.460 | accept | 0.798 | 0.456 | 1.555 | nan | 1.673 | 0.442 | 0.798 | 0.793 | 10.000 | 21.976 | 15.962 | 23.890 | 0.953 |
| batch10 | value_network | 0.460 | refuse | 0.801 | 0.453 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 21.478 | 15.715 | 23.500 | 0.955 |
| fcfs | bandit | 0.100 | accept | 0.609 | 0.187 | 3.325 | nan | 3.320 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| fcfs | bandit | 0.100 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| fcfs | bandit | 0.460 | accept | 0.596 | 0.214 | 3.177 | 0.222 | 3.170 | nan | 0.630 | 0.214 | 10.000 | 85.468 | 12.255 | 15.320 | 0.741 |
| fcfs | bandit | 0.460 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| fcfs | best_response_q | 0.100 | accept | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| fcfs | best_response_q | 0.100 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| fcfs | best_response_q | 0.460 | accept | 0.721 | 0.250 | 2.328 | nan | 2.678 | 1.306 | 0.721 | 0.383 | 10.000 | 30.620 | 14.667 | 26.121 | 0.923 |
| fcfs | best_response_q | 0.460 | refuse | 0.700 | 0.236 | 2.477 | nan | 2.832 | 1.326 | 0.700 | 0.349 | 10.000 | 32.151 | 14.319 | 23.411 | 0.917 |
| fcfs | tabular_q | 0.100 | accept | 0.801 | 0.288 | 1.530 | nan | nan | 1.304 | 0.801 | 0.524 | 10.000 | 31.882 | 18.577 | 33.900 | 0.916 |
| fcfs | tabular_q | 0.100 | refuse | 0.801 | 0.288 | 1.530 | nan | nan | 1.303 | 0.801 | 0.525 | 10.000 | 31.969 | 18.613 | 33.960 | 0.916 |
| fcfs | tabular_q | 0.460 | accept | 0.801 | 0.302 | 1.530 | nan | nan | 0.635 | 0.801 | 0.736 | 10.000 | 105.098 | 55.203 | 114.220 | 0.684 |
| fcfs | tabular_q | 0.460 | refuse | 0.801 | 0.302 | 1.530 | nan | nan | 0.635 | 0.801 | 0.736 | 10.000 | 105.121 | 55.230 | 114.080 | 0.684 |
| fcfs | value_network | 0.100 | accept | 0.801 | 0.288 | 1.530 | nan | 1.711 | 1.308 | 0.801 | 0.523 | 10.000 | 31.398 | 18.376 | 33.860 | 0.918 |
| fcfs | value_network | 0.100 | refuse | 0.801 | 0.288 | 1.530 | nan | nan | 1.303 | 0.801 | 0.525 | 10.000 | 31.950 | 18.605 | 33.940 | 0.916 |
| fcfs | value_network | 0.460 | accept | 0.801 | 0.302 | 1.530 | nan | nan | 0.661 | 0.801 | 0.728 | 10.000 | 102.154 | 53.550 | 110.060 | 0.692 |
| fcfs | value_network | 0.460 | refuse | 0.801 | 0.302 | 1.530 | nan | nan | 0.668 | 0.801 | 0.726 | 10.000 | 101.309 | 53.081 | 110.500 | 0.695 |
| lottery_10 | bandit | 0.100 | accept | 0.801 | 0.462 | 1.531 | nan | 1.468 | 0.426 | 0.801 | 0.789 | 10.000 | 16.535 | 13.252 | 17.600 | 0.974 |
| lottery_10 | bandit | 0.100 | refuse | 0.764 | 0.495 | 1.851 | nan | 1.834 | 0.277 | 0.764 | 0.825 | 10.000 | 17.650 | 13.804 | 19.400 | 0.970 |
| lottery_10 | bandit | 0.460 | accept | 0.801 | 0.462 | 1.531 | nan | 1.468 | 0.426 | 0.801 | 0.789 | 10.000 | 16.536 | 13.253 | 17.600 | 0.974 |
| lottery_10 | bandit | 0.460 | refuse | 0.760 | 0.498 | 1.882 | nan | 1.866 | 0.253 | 0.760 | 0.829 | 10.000 | 18.167 | 14.065 | 20.120 | 0.968 |
| lottery_10 | best_response_q | 0.100 | accept | 0.756 | 0.500 | 1.914 | nan | 1.901 | 0.236 | 0.756 | 0.829 | 10.000 | 18.107 | 14.023 | 20.160 | 0.968 |
| lottery_10 | best_response_q | 0.100 | refuse | 0.756 | 0.500 | 1.916 | nan | 1.902 | 0.235 | 0.756 | 0.830 | 10.000 | 18.120 | 14.030 | 20.200 | 0.968 |
| lottery_10 | best_response_q | 0.460 | accept | 0.756 | 0.501 | 1.910 | nan | 1.896 | 0.231 | 0.756 | 0.833 | 10.000 | 18.291 | 14.125 | 20.360 | 0.967 |
| lottery_10 | best_response_q | 0.460 | refuse | 0.756 | 0.502 | 1.915 | nan | 1.900 | 0.228 | 0.756 | 0.833 | 10.000 | 18.336 | 14.148 | 20.460 | 0.967 |
| lottery_10 | tabular_q | 0.100 | accept | 0.783 | 0.477 | 1.684 | nan | 1.637 | 0.350 | 0.783 | 0.806 | 10.000 | 17.167 | 13.562 | 18.650 | 0.972 |
| lottery_10 | tabular_q | 0.100 | refuse | 0.783 | 0.477 | 1.686 | nan | 1.643 | 0.349 | 0.783 | 0.806 | 10.000 | 17.178 | 13.568 | 18.650 | 0.972 |
| lottery_10 | tabular_q | 0.460 | accept | 0.783 | 0.477 | 1.681 | nan | 1.634 | 0.349 | 0.783 | 0.807 | 10.000 | 17.229 | 13.598 | 18.700 | 0.972 |
| lottery_10 | tabular_q | 0.460 | refuse | 0.783 | 0.478 | 1.682 | nan | 1.638 | 0.348 | 0.783 | 0.807 | 10.000 | 17.241 | 13.604 | 18.720 | 0.972 |
| lottery_10 | value_network | 0.100 | accept | 0.754 | 0.501 | 1.933 | nan | 1.920 | 0.225 | 0.754 | 0.831 | 10.000 | 18.254 | 14.093 | 20.449 | 0.968 |
| lottery_10 | value_network | 0.100 | refuse | 0.754 | 0.501 | 1.933 | nan | 1.920 | 0.225 | 0.754 | 0.830 | 10.000 | 18.261 | 14.096 | 20.434 | 0.968 |
| lottery_10 | value_network | 0.460 | accept | 0.754 | 0.502 | 1.927 | nan | 1.912 | 0.218 | 0.754 | 0.835 | 10.000 | 18.492 | 14.226 | 20.696 | 0.967 |
| lottery_10 | value_network | 0.460 | refuse | 0.754 | 0.502 | 1.926 | nan | 1.912 | 0.220 | 0.754 | 0.834 | 10.000 | 18.465 | 14.211 | 20.650 | 0.967 |
| oracle | bandit | 0.100 | accept | 0.801 | 0.474 | 1.529 | 0.248 | nan | 0.457 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | bandit | 0.100 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| oracle | bandit | 0.460 | accept | 0.801 | 0.474 | 1.529 | 0.248 | nan | 0.457 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | bandit | 0.460 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| oracle | best_response_q | 0.100 | accept | 0.791 | 0.483 | 1.608 | nan | 1.560 | 0.419 | 0.791 | 0.800 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | best_response_q | 0.100 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| oracle | best_response_q | 0.460 | accept | 0.796 | 0.479 | 1.569 | nan | 1.468 | 0.439 | 0.796 | 0.795 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | best_response_q | 0.460 | refuse | 0.796 | 0.478 | 1.563 | nan | 1.452 | 0.442 | 0.796 | 0.794 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | tabular_q | 0.100 | accept | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | tabular_q | 0.100 | refuse | 0.801 | 0.474 | 1.532 | nan | 1.369 | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | tabular_q | 0.460 | accept | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | tabular_q | 0.460 | refuse | 0.801 | 0.474 | 1.532 | nan | 1.369 | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | value_network | 0.100 | accept | 0.794 | 0.480 | 1.582 | nan | 1.550 | 0.433 | 0.794 | 0.797 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | value_network | 0.100 | refuse | 0.794 | 0.479 | 1.577 | nan | 1.533 | 0.437 | 0.794 | 0.796 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | value_network | 0.460 | accept | 0.794 | 0.480 | 1.578 | nan | 1.544 | 0.435 | 0.794 | 0.796 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| oracle | value_network | 0.460 | refuse | 0.794 | 0.480 | 1.583 | nan | 1.537 | 0.434 | 0.794 | 0.797 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| pi | bandit | 0.100 | accept | 0.801 | 0.473 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.594 | 10.295 | 11.000 | 0.998 |
| pi | bandit | 0.100 | refuse | 0.799 | 0.474 | 1.541 | nan | 1.594 | 0.451 | 0.799 | 0.792 | 10.000 | 10.595 | 10.296 | 11.000 | 0.998 |
| pi | bandit | 0.460 | accept | 0.801 | 0.473 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.594 | 10.295 | 11.000 | 0.998 |
| pi | bandit | 0.460 | refuse | 0.799 | 0.474 | 1.541 | nan | 1.594 | 0.451 | 0.799 | 0.792 | 10.000 | 10.595 | 10.296 | 11.000 | 0.998 |
| pi | best_response_q | 0.100 | accept | 0.793 | 0.481 | 1.598 | nan | 1.744 | 0.416 | 0.793 | 0.798 | 10.000 | 10.607 | 10.302 | 11.000 | 0.998 |
| pi | best_response_q | 0.100 | refuse | 0.793 | 0.481 | 1.598 | nan | 1.744 | 0.416 | 0.793 | 0.798 | 10.000 | 10.607 | 10.302 | 11.000 | 0.998 |
| pi | best_response_q | 0.460 | accept | 0.793 | 0.481 | 1.598 | nan | 1.744 | 0.416 | 0.793 | 0.798 | 10.000 | 10.607 | 10.302 | 11.000 | 0.998 |
| pi | best_response_q | 0.460 | refuse | 0.793 | 0.481 | 1.598 | nan | 1.744 | 0.416 | 0.793 | 0.798 | 10.000 | 10.607 | 10.302 | 11.000 | 0.998 |
| pi | tabular_q | 0.100 | accept | 0.796 | 0.477 | 1.563 | nan | 1.500 | 0.443 | 0.796 | 0.794 | 10.000 | 10.590 | 10.294 | 11.000 | 0.998 |
| pi | tabular_q | 0.100 | refuse | 0.797 | 0.476 | 1.562 | nan | 1.478 | 0.444 | 0.797 | 0.794 | 10.000 | 10.591 | 10.294 | 11.000 | 0.998 |
| pi | tabular_q | 0.460 | accept | 0.794 | 0.478 | 1.574 | nan | 1.503 | 0.438 | 0.794 | 0.796 | 10.000 | 10.590 | 10.293 | 11.000 | 0.998 |
| pi | tabular_q | 0.460 | refuse | 0.795 | 0.478 | 1.574 | nan | 1.516 | 0.438 | 0.795 | 0.796 | 10.000 | 10.590 | 10.294 | 11.000 | 0.998 |
| pi | value_network | 0.100 | accept | 0.790 | 0.482 | 1.614 | nan | 1.575 | 0.418 | 0.790 | 0.800 | 10.000 | 10.584 | 10.290 | 11.000 | 0.998 |
| pi | value_network | 0.100 | refuse | 0.782 | 0.489 | 1.675 | nan | 1.654 | 0.388 | 0.782 | 0.807 | 10.000 | 10.576 | 10.286 | 11.000 | 0.998 |
| pi | value_network | 0.460 | accept | 0.789 | 0.483 | 1.618 | nan | 1.599 | 0.413 | 0.789 | 0.802 | 10.000 | 10.584 | 10.291 | 11.000 | 0.998 |
| pi | value_network | 0.460 | refuse | 0.784 | 0.487 | 1.659 | nan | 1.623 | 0.396 | 0.784 | 0.806 | 10.000 | 10.580 | 10.289 | 11.000 | 0.998 |
| predictor | bandit | 0.100 | accept | 0.785 | 0.489 | 1.659 | nan | 1.634 | 0.389 | 0.785 | 0.806 | 10.000 | 10.005 | 10.003 | 10.000 | 1.000 |
| predictor | bandit | 0.100 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| predictor | bandit | 0.460 | accept | 0.783 | 0.489 | 1.664 | nan | 1.625 | 0.389 | 0.783 | 0.806 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | bandit | 0.460 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| predictor | best_response_q | 0.100 | accept | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| predictor | best_response_q | 0.100 | refuse | 0.609 | 0.187 | 3.326 | nan | 3.321 | nan | 0.609 | 0.187 | 10.000 | nan | 10.000 | 10.000 | nan |
| predictor | best_response_q | 0.460 | accept | 0.774 | 0.497 | 1.735 | nan | 1.715 | 0.346 | 0.774 | 0.815 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | best_response_q | 0.460 | refuse | 0.774 | 0.498 | 1.738 | nan | 1.719 | 0.345 | 0.774 | 0.815 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | tabular_q | 0.100 | accept | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | tabular_q | 0.100 | refuse | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | tabular_q | 0.460 | accept | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | tabular_q | 0.460 | refuse | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | value_network | 0.100 | accept | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | value_network | 0.100 | refuse | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | value_network | 0.460 | accept | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| predictor | value_network | 0.460 | refuse | 0.801 | 0.474 | 1.530 | nan | nan | 0.456 | 0.801 | 0.790 | 10.000 | 10.000 | 10.000 | 10.000 | 1.000 |
| random_order | bandit | 0.100 | accept | 0.706 | 0.554 | 1.956 | nan | 0.265 | 0.248 | 0.706 | 0.876 | 10.000 | 14.050 | 12.010 | 16.700 | 0.984 |
| random_order | bandit | 0.100 | refuse | 0.706 | 0.554 | 1.957 | nan | 0.283 | 0.245 | 0.706 | 0.876 | 10.000 | 14.078 | 12.024 | 16.750 | 0.984 |
| random_order | bandit | 0.460 | accept | 0.707 | 0.554 | 1.946 | nan | 0.262 | 0.243 | 0.707 | 0.878 | 10.000 | 14.377 | 12.180 | 17.000 | 0.983 |
| random_order | bandit | 0.460 | refuse | 0.707 | 0.554 | 1.948 | nan | 0.295 | 0.234 | 0.707 | 0.878 | 10.000 | 14.502 | 12.242 | 17.180 | 0.982 |
| random_order | best_response_q | 0.100 | accept | 0.704 | 0.553 | 1.965 | nan | 0.274 | 0.254 | 0.704 | 0.872 | 10.000 | 13.837 | 11.897 | 16.350 | 0.985 |
| random_order | best_response_q | 0.100 | refuse | 0.704 | 0.553 | 1.966 | nan | 0.273 | 0.255 | 0.704 | 0.872 | 10.000 | 13.837 | 11.897 | 16.370 | 0.985 |
| random_order | best_response_q | 0.460 | accept | 0.704 | 0.553 | 1.968 | nan | 0.279 | 0.255 | 0.704 | 0.872 | 10.000 | 13.794 | 11.874 | 16.340 | 0.985 |
| random_order | best_response_q | 0.460 | refuse | 0.704 | 0.553 | 1.969 | nan | 0.279 | 0.254 | 0.704 | 0.872 | 10.000 | 13.800 | 11.878 | 16.310 | 0.985 |
| random_order | tabular_q | 0.100 | accept | 0.704 | 0.553 | 1.969 | nan | 0.275 | 0.256 | 0.704 | 0.872 | 10.000 | 13.784 | 11.870 | 16.320 | 0.985 |
| random_order | tabular_q | 0.100 | refuse | 0.704 | 0.553 | 1.969 | nan | 0.275 | 0.256 | 0.704 | 0.872 | 10.000 | 13.784 | 11.870 | 16.320 | 0.985 |
| random_order | tabular_q | 0.460 | accept | 0.704 | 0.553 | 1.969 | nan | 0.275 | 0.255 | 0.704 | 0.872 | 10.000 | 13.787 | 11.872 | 16.320 | 0.985 |
| random_order | tabular_q | 0.460 | refuse | 0.704 | 0.553 | 1.969 | nan | 0.275 | 0.255 | 0.704 | 0.872 | 10.000 | 13.787 | 11.872 | 16.320 | 0.985 |
| random_order | value_network | 0.100 | accept | 0.703 | 0.553 | 1.969 | nan | 0.271 | 0.257 | 0.703 | 0.871 | 10.000 | 13.759 | 11.857 | 16.294 | 0.985 |
| random_order | value_network | 0.100 | refuse | 0.704 | 0.553 | 1.967 | nan | 0.270 | 0.256 | 0.704 | 0.872 | 10.000 | 13.801 | 11.879 | 16.387 | 0.985 |
| random_order | value_network | 0.460 | accept | 0.704 | 0.553 | 1.967 | nan | 0.270 | 0.255 | 0.704 | 0.873 | 10.000 | 13.821 | 11.890 | 16.379 | 0.985 |
| random_order | value_network | 0.460 | refuse | 0.704 | 0.553 | 1.966 | nan | 0.270 | 0.255 | 0.704 | 0.873 | 10.000 | 13.821 | 11.890 | 16.418 | 0.985 |

### Welfare against waits and CIT across cells (Spearman)

| welfare | measure | cells | spearman | p |
|---|---|---|---|---|
| welfare_healthy | wait_healthy_safe | 1120 | -0.995 | 0.000 |
| welfare_healthy | wait_unhealthy_safe | 697 | -0.359 | 0.000 |
| welfare_healthy | wait_unhealthy_risky | 982 | 0.898 | 0.000 |
| welfare_healthy | cit_transplanted_mean | 1120 | 0.235 | 0.000 |
| welfare_unhealthy | wait_healthy_safe | 1120 | 0.169 | 0.000 |
| welfare_unhealthy | wait_unhealthy_safe | 697 | -0.712 | 0.000 |
| welfare_unhealthy | wait_unhealthy_risky | 982 | -0.830 | 0.000 |
| welfare_unhealthy | cit_transplanted_mean | 1120 | -0.030 | 0.324 |
| welfare_all | wait_healthy_safe | 1120 | -0.499 | 0.000 |
| welfare_all | wait_unhealthy_safe | 697 | -0.554 | 0.000 |
| welfare_all | wait_unhealthy_risky | 982 | 0.055 | 0.086 |
| welfare_all | cit_transplanted_mean | 1120 | -0.412 | 0.000 |

## Block H: frozen ML predictor

### ML predictor learning every round or frozen, best-response Q

| eps | predictor | seeds | congested_seeds | welfare_all | discard_risky |
|---|---|---|---|---|---|
| 0.100 | predictor learning every round | 10 | 10 | 0.399 | 1.000 |
| 0.100 | predictor frozen (trained with tabular Q) | 10 | 4 | 0.525 | 0.495 |
| 0.460 | predictor learning every round | 10 | 0 | 0.637 | 0.000 |
| 0.460 | predictor frozen (trained with tabular Q) | 10 | 5 | 0.517 | 0.518 |

### ML predictor on the next round's risky offers to the unhealthy: last defined AUC (none once nobody accepts) and acceptance share in the last training round (mean over seeds)

| agent | eps | start | seeds | auc_last_defined | seeds_with_auc | round_of_last_auc | last_round | accept_share_last_round |
|---|---|---|---|---|---|---|---|---|
| bandit | 0.100 | accept | 10 | 0.705 | 10 | 20.100 | 20.100 | 0.696 |
| bandit | 0.100 | refuse | 10 | 0.971 | 10 | 8.000 | 8.000 | 0.000 |
| bandit | 0.460 | accept | 10 | 0.747 | 10 | 16.800 | 16.800 | 0.644 |
| bandit | 0.460 | refuse | 10 | 0.969 | 10 | 8.000 | 8.000 | 0.000 |
| best_response_q | 0.100 | accept | 10 | 0.379 | 10 | 2.400 | 12.800 | 0.000 |
| best_response_q | 0.100 | refuse | 10 | nan | 0 | nan | 11.100 | 0.000 |
| best_response_q | 0.460 | accept | 10 | 0.802 | 10 | 29.000 | 29.000 | 0.358 |
| best_response_q | 0.460 | refuse | 10 | 0.799 | 10 | 29.100 | 29.100 | 0.365 |
| tabular_q | 0.100 | accept | 10 | 1.000 | 10 | 10.700 | 11.000 | 0.997 |
| tabular_q | 0.100 | refuse | 10 | 0.950 | 10 | 12.700 | 12.700 | 0.994 |
| tabular_q | 0.460 | accept | 10 | 1.000 | 10 | 11.000 | 11.000 | 0.464 |
| tabular_q | 0.460 | refuse | 10 | 1.000 | 10 | 12.500 | 12.500 | 0.436 |
| value_network | 0.100 | accept | 10 | 0.893 | 10 | 21.900 | 22.400 | 0.811 |
| value_network | 0.100 | refuse | 10 | 0.940 | 10 | 21.300 | 21.400 | 0.997 |
| value_network | 0.460 | accept | 10 | 1.000 | 10 | 28.500 | 28.500 | 0.455 |
| value_network | 0.460 | refuse | 10 | 0.942 | 10 | 18.700 | 18.700 | 0.401 |

## Block B: level 0 (AJQ Example 1)

### Level 0: AJQ profile reached (number of seeds)

| agent | start | eq1 | eq2 |
|---|---|---|---|
| bandit | accept | 10 | 0 |
| bandit | refuse | 0 | 10 |
| best_response_q | accept | 4 | 6 |
| best_response_q | refuse | 4 | 6 |
| tabular_q | accept | 10 | 0 |
| tabular_q | refuse | 10 | 0 |
| value_network | accept | 10 | 0 |
| value_network | refuse | 10 | 0 |

### Level 0: simulated outcomes next to AJQ's fluid limit

| agent | start | profile | seeds | wait_safe | ajq_wait_safe | wait_risky | ajq_wait_risky | discard_risky | ajq_discard_risky | welfare_healthy | ajq_welfare_healthy | welfare_unhealthy | ajq_welfare_unhealthy | risky_offers_accepted_healthy | small_group_healthy | risky_offers_accepted_unhealthy | small_group_unhealthy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bandit | accept | eq1 | 10 | 1.529 | 1.488 | 0.589 | 0.446 | 0.063 | 0.000 | 0.801 | 0.800 | 0.450 | 0.480 | 0.000 | -0.024 | 1.000 | -0.002 |
| bandit | refuse | eq2 | 10 | 3.324 | 3.309 | nan | nan | 1.000 | 1.000 | 0.609 | 0.609 | 0.187 | 0.191 | 0.000 | -0.004 | 0.000 | 0.005 |
| best_response_q | accept | eq1 | 4 | 1.662 | 1.488 | 0.586 | 0.446 | 0.160 | 0.000 | 0.791 | 0.800 | 0.437 | 0.480 | 0.000 | -0.025 | 0.215 | 0.005 |
| best_response_q | accept | eq2 | 6 | 2.945 | 3.309 | 0.526 | nan | 0.860 | 1.000 | 0.655 | 0.609 | 0.250 | 0.191 | 0.000 | -0.012 | 0.011 | 0.004 |
| best_response_q | refuse | eq1 | 4 | 1.741 | 1.488 | 0.592 | 0.446 | 0.221 | 0.000 | 0.784 | 0.800 | 0.428 | 0.480 | 0.000 | -0.026 | 0.377 | 0.000 |
| best_response_q | refuse | eq2 | 6 | 3.007 | 3.309 | 0.497 | nan | 0.910 | 1.000 | 0.648 | 0.609 | 0.240 | 0.191 | 0.000 | -0.010 | 0.011 | 0.003 |
| tabular_q | accept | eq1 | 10 | 1.530 | 1.488 | 0.589 | 0.446 | 0.063 | 0.000 | 0.801 | 0.800 | 0.450 | 0.480 | 0.000 | -0.024 | 1.000 | -0.002 |
| tabular_q | refuse | eq1 | 10 | 1.530 | 1.488 | 0.589 | 0.446 | 0.063 | 0.000 | 0.801 | 0.800 | 0.450 | 0.480 | 0.000 | -0.024 | 1.000 | -0.002 |
| value_network | accept | eq1 | 10 | 1.530 | 1.488 | 0.589 | 0.446 | 0.063 | 0.000 | 0.801 | 0.800 | 0.450 | 0.480 | 0.000 | -0.024 | 1.000 | -0.002 |
| value_network | refuse | eq1 | 10 | 1.530 | 1.488 | 0.589 | 0.446 | 0.063 | 0.000 | 0.801 | 0.800 | 0.450 | 0.480 | 0.000 | -0.024 | 1.000 | -0.002 |

## Block C: convergence over 100 rounds

### Convergence: round 30 vs rounds 31-100 (training worlds)

| agent | mechanism | seed | welfare_all_30 | welfare_all_31_100 | discard_risky_30 | discard_risky_31_100 | rounds_frontier_changes_after_30 | mean_abs_dV_31_100 |
|---|---|---|---|---|---|---|---|---|
| bandit | fcfs | 1000 | 0.407 | 0.399 | 1.000 | 1.000 | 10 | nan |
| bandit | fcfs | 3000 | 0.404 | 0.401 | 1.000 | 1.000 | 0 | nan |
| bandit | lottery_10 | 1000 | 0.640 | 0.630 | 0.004 | 0.007 | 3 | nan |
| bandit | lottery_10 | 3000 | 0.640 | 0.631 | 0.011 | 0.007 | 3 | nan |
| bandit | pi | 1000 | 0.647 | 0.639 | 0.000 | 0.000 | 0 | nan |
| bandit | pi | 3000 | 0.650 | 0.640 | 0.000 | 0.000 | 0 | nan |
| best_response_q | fcfs | 1000 | 0.407 | 0.399 | 1.000 | 1.000 | 0 | 0.007 |
| best_response_q | fcfs | 3000 | 0.404 | 0.401 | 1.000 | 1.000 | 0 | 0.008 |
| best_response_q | lottery_10 | 1000 | 0.638 | 0.629 | 0.009 | 0.011 | 66 | 0.009 |
| best_response_q | lottery_10 | 3000 | 0.639 | 0.630 | 0.016 | 0.011 | 64 | 0.009 |
| best_response_q | pi | 1000 | 0.648 | 0.639 | 0.000 | 0.000 | 52 | 0.027 |
| best_response_q | pi | 3000 | 0.649 | 0.638 | 0.000 | 0.009 | 52 | 0.036 |
| tabular_q | fcfs | 1000 | 0.563 | 0.545 | 0.290 | 0.339 | 51 | 0.004 |
| tabular_q | fcfs | 3000 | 0.559 | 0.549 | 0.364 | 0.330 | 66 | 0.004 |
| tabular_q | lottery_10 | 1000 | 0.643 | 0.633 | 0.000 | 0.000 | 70 | 0.006 |
| tabular_q | lottery_10 | 3000 | 0.640 | 0.632 | 0.006 | 0.004 | 69 | 0.007 |
| tabular_q | pi | 1000 | 0.648 | 0.639 | 0.000 | 0.000 | 69 | 0.026 |
| tabular_q | pi | 3000 | 0.650 | 0.640 | 0.000 | 0.000 | 67 | 0.019 |
| value_network | fcfs | 1000 | 0.563 | 0.544 | 0.290 | 0.350 | 67 | 0.010 |
| value_network | fcfs | 3000 | 0.559 | 0.536 | 0.365 | 0.426 | 67 | 0.033 |
| value_network | lottery_10 | 1000 | 0.639 | 0.631 | 0.005 | 0.004 | 64 | 0.008 |
| value_network | lottery_10 | 3000 | 0.640 | 0.632 | 0.006 | 0.005 | 68 | 0.010 |
| value_network | pi | 1000 | 0.645 | 0.638 | 0.002 | 0.001 | 70 | 0.030 |
| value_network | pi | 3000 | 0.650 | 0.640 | 0.000 | 0.001 | 70 | 0.026 |

## Block D: market maps

### Market maps (25 markets): gain over FCFS with best-response Q and spread over the 4 learners

| mechanism | gain_mean | gain_max | gain_min | spread_mean | spread_max |
|---|---|---|---|---|---|
| fcfs | 0.000 | 0.000 | 0.000 | 0.084 | 0.357 |
| batch10 | 0.048 | 0.325 | -0.000 | 0.107 | 0.356 |
| oracle | 0.103 | 0.407 | 0.000 | 0.081 | 0.331 |
| predictor | 0.010 | 0.085 | -0.008 | 0.159 | 0.401 |
| pi | 0.112 | 0.394 | -0.000 | 0.088 | 0.356 |
| random_order | 0.165 | 0.384 | -0.000 | 0.030 | 0.145 |
| lottery_10 | 0.088 | 0.325 | 0.000 | 0.094 | 0.384 |

### Market maps: best mechanism (welfare, all) per market and agent

| risky_share | unhealthy_share | bandit | best_response_q | tabular_q | value_network | agents_agree |
|---|---|---|---|---|---|---|
| 0.100 | 0.100 | oracle | pi | oracle | oracle | False |
| 0.100 | 0.300 | random_order | random_order | oracle | oracle | False |
| 0.100 | 0.500 | random_order | random_order | oracle | predictor | False |
| 0.100 | 0.700 | random_order | random_order | random_order | random_order | True |
| 0.100 | 0.900 | random_order | batch10 | batch10 | batch10 | False |
| 0.300 | 0.100 | oracle | oracle | oracle | oracle | True |
| 0.300 | 0.300 | oracle | pi | oracle | oracle | False |
| 0.300 | 0.500 | random_order | random_order | predictor | oracle | False |
| 0.300 | 0.700 | random_order | pi | pi | random_order | False |
| 0.300 | 0.900 | random_order | random_order | lottery_10 | predictor | False |
| 0.500 | 0.100 | oracle | oracle | oracle | oracle | True |
| 0.500 | 0.300 | oracle | oracle | oracle | oracle | True |
| 0.500 | 0.500 | oracle | oracle | oracle | predictor | False |
| 0.500 | 0.700 | random_order | random_order | random_order | oracle | False |
| 0.500 | 0.900 | random_order | random_order | oracle | oracle | False |
| 0.700 | 0.100 | predictor | random_order | lottery_10 | oracle | False |
| 0.700 | 0.300 | oracle | pi | predictor | pi | False |
| 0.700 | 0.500 | oracle | oracle | oracle | oracle | True |
| 0.700 | 0.700 | oracle | oracle | oracle | predictor | False |
| 0.700 | 0.900 | batch10 | random_order | random_order | random_order | False |
| 0.900 | 0.100 | random_order | random_order | pi | pi | False |
| 0.900 | 0.300 | random_order | random_order | pi | pi | False |
| 0.900 | 0.500 | random_order | random_order | pi | oracle | False |
| 0.900 | 0.700 | pi | oracle | pi | predictor | False |
| 0.900 | 0.900 | oracle | oracle | oracle | oracle | True |

The best mechanism is the same for every agent in 24% of the markets.

## Block F: robustness

### Robustness: change vs the base case (eps 0.1, start accept, same seeds)

| scenario | agent | mechanism | seeds | welfare_all | change | change_ci95 | discard_risky | discard_change |
|---|---|---|---|---|---|---|---|---|
| blood groups | bandit | batch10 | 5 | 0.629 | 0.001 | 0.001 | 0.002 | 0.002 |
| blood groups | bandit | fcfs | 5 | 0.442 | 0.043 | 0.001 | 0.797 | -0.203 |
| blood groups | bandit | lottery_10 | 5 | 0.624 | -0.008 | 0.002 | 0.013 | 0.013 |
| blood groups | bandit | oracle | 5 | 0.631 | -0.007 | 0.001 | 0.002 | 0.002 |
| blood groups | bandit | pi | 5 | 0.631 | -0.007 | 0.001 | 0.002 | 0.002 |
| blood groups | bandit | predictor | 5 | 0.636 | -0.001 | 0.001 | 0.005 | 0.005 |
| blood groups | bandit | random_order | 5 | 0.624 | -0.006 | 0.000 | 0.010 | 0.004 |
| blood groups | best_response_q | batch10 | 5 | 0.603 | 0.020 | 0.064 | 0.087 | -0.164 |
| blood groups | best_response_q | fcfs | 5 | 0.462 | 0.063 | 0.034 | 0.716 | -0.284 |
| blood groups | best_response_q | lottery_10 | 5 | 0.613 | -0.016 | 0.016 | 0.037 | 0.032 |
| blood groups | best_response_q | oracle | 5 | 0.619 | -0.018 | 0.016 | 0.027 | 0.027 |
| blood groups | best_response_q | pi | 5 | 0.596 | -0.041 | 0.050 | 0.124 | 0.124 |
| blood groups | best_response_q | predictor | 5 | 0.635 | 0.236 | 0.001 | 0.008 | -0.992 |
| blood groups | best_response_q | random_order | 5 | 0.608 | -0.021 | 0.017 | 0.073 | 0.061 |
| blood groups | tabular_q | batch10 | 5 | 0.632 | 0.004 | 0.000 | 0.009 | 0.009 |
| blood groups | tabular_q | fcfs | 5 | 0.569 | 0.023 | 0.002 | 0.248 | -0.100 |
| blood groups | tabular_q | lottery_10 | 5 | 0.625 | -0.005 | 0.002 | 0.025 | 0.022 |
| blood groups | tabular_q | oracle | 5 | 0.635 | -0.003 | 0.000 | 0.009 | 0.009 |
| blood groups | tabular_q | pi | 5 | 0.635 | -0.002 | 0.000 | 0.009 | 0.009 |
| blood groups | tabular_q | predictor | 5 | 0.635 | -0.003 | 0.000 | 0.009 | 0.009 |
| blood groups | tabular_q | random_order | 5 | 0.622 | -0.007 | 0.001 | 0.027 | 0.013 |
| blood groups | value_network | batch10 | 5 | 0.632 | 0.004 | 0.001 | 0.010 | 0.010 |
| blood groups | value_network | fcfs | 5 | 0.553 | 0.007 | 0.030 | 0.354 | 0.004 |
| blood groups | value_network | lottery_10 | 5 | 0.623 | -0.005 | 0.001 | 0.033 | 0.027 |
| blood groups | value_network | oracle | 5 | 0.636 | -0.002 | 0.001 | 0.010 | 0.010 |
| blood groups | value_network | pi | 5 | 0.635 | -0.002 | 0.001 | 0.011 | 0.010 |
| blood groups | value_network | predictor | 5 | 0.635 | -0.003 | 0.001 | 0.011 | 0.011 |
| blood groups | value_network | random_order | 5 | 0.613 | -0.016 | 0.006 | 0.064 | 0.050 |
| decision noise 0.1 | bandit | batch10 | 5 | 0.628 | 0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | bandit | fcfs | 5 | 0.399 | 0.000 | 0.000 | 1.000 | 0.000 |
| decision noise 0.1 | bandit | lottery_10 | 5 | 0.632 | 0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | bandit | oracle | 5 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | bandit | pi | 5 | 0.638 | 0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | bandit | predictor | 5 | 0.637 | 0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | bandit | random_order | 5 | 0.630 | 0.000 | 0.000 | 0.006 | 0.000 |
| decision noise 0.1 | best_response_q | batch10 | 5 | 0.628 | 0.045 | 0.064 | 0.000 | -0.251 |
| decision noise 0.1 | best_response_q | fcfs | 5 | 0.399 | 0.001 | 0.001 | 0.997 | -0.003 |
| decision noise 0.1 | best_response_q | lottery_10 | 5 | 0.625 | -0.004 | 0.002 | 0.018 | 0.012 |
| decision noise 0.1 | best_response_q | oracle | 5 | 0.637 | -0.000 | 0.001 | 0.000 | 0.000 |
| decision noise 0.1 | best_response_q | pi | 5 | 0.636 | -0.002 | 0.001 | 0.000 | 0.000 |
| decision noise 0.1 | best_response_q | predictor | 5 | 0.400 | 0.001 | 0.001 | 0.996 | -0.004 |
| decision noise 0.1 | best_response_q | random_order | 5 | 0.622 | -0.006 | 0.000 | 0.030 | 0.018 |
| decision noise 0.1 | tabular_q | batch10 | 5 | 0.628 | -0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | tabular_q | fcfs | 5 | 0.545 | -0.001 | 0.000 | 0.350 | 0.002 |
| decision noise 0.1 | tabular_q | lottery_10 | 5 | 0.628 | -0.002 | 0.002 | 0.010 | 0.007 |
| decision noise 0.1 | tabular_q | oracle | 5 | 0.638 | -0.001 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | tabular_q | pi | 5 | 0.622 | -0.015 | 0.012 | 0.064 | 0.064 |
| decision noise 0.1 | tabular_q | predictor | 5 | 0.637 | -0.001 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | tabular_q | random_order | 5 | 0.622 | -0.007 | 0.000 | 0.034 | 0.020 |
| decision noise 0.1 | value_network | batch10 | 5 | 0.628 | -0.000 | 0.000 | 0.000 | 0.000 |
| decision noise 0.1 | value_network | fcfs | 5 | 0.545 | -0.001 | 0.000 | 0.350 | -0.000 |
| decision noise 0.1 | value_network | lottery_10 | 5 | 0.625 | -0.004 | 0.001 | 0.018 | 0.012 |
| decision noise 0.1 | value_network | oracle | 5 | 0.637 | -0.000 | 0.001 | 0.000 | 0.000 |
| decision noise 0.1 | value_network | pi | 5 | 0.628 | -0.009 | 0.010 | 0.043 | 0.042 |
| decision noise 0.1 | value_network | predictor | 5 | 0.637 | -0.001 | 0.001 | 0.000 | 0.000 |
| decision noise 0.1 | value_network | random_order | 5 | 0.621 | -0.007 | 0.003 | 0.036 | 0.022 |
| supply sd 0.2 | bandit | batch10 | 5 | 0.633 | 0.005 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | bandit | fcfs | 5 | 0.399 | 0.000 | 0.000 | 1.000 | 0.000 |
| supply sd 0.2 | bandit | lottery_10 | 5 | 0.636 | 0.004 | 0.000 | 0.006 | 0.006 |
| supply sd 0.2 | bandit | oracle | 5 | 0.645 | 0.007 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | bandit | pi | 5 | 0.644 | 0.007 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | bandit | predictor | 5 | 0.643 | 0.006 | 0.002 | 0.002 | 0.002 |
| supply sd 0.2 | bandit | random_order | 5 | 0.632 | 0.002 | 0.000 | 0.020 | 0.015 |
| supply sd 0.2 | best_response_q | batch10 | 5 | 0.556 | -0.026 | 0.147 | 0.416 | 0.165 |
| supply sd 0.2 | best_response_q | fcfs | 5 | 0.399 | 0.000 | 0.000 | 1.000 | 0.000 |
| supply sd 0.2 | best_response_q | lottery_10 | 5 | 0.631 | 0.002 | 0.002 | 0.018 | 0.013 |
| supply sd 0.2 | best_response_q | oracle | 5 | 0.643 | 0.006 | 0.001 | 0.001 | 0.001 |
| supply sd 0.2 | best_response_q | pi | 5 | 0.644 | 0.006 | 0.002 | 0.001 | 0.001 |
| supply sd 0.2 | best_response_q | predictor | 5 | 0.399 | 0.000 | 0.000 | 1.000 | 0.000 |
| supply sd 0.2 | best_response_q | random_order | 5 | 0.631 | 0.002 | 0.001 | 0.028 | 0.016 |
| supply sd 0.2 | tabular_q | batch10 | 5 | 0.633 | 0.005 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | tabular_q | fcfs | 5 | 0.542 | -0.004 | 0.000 | 0.362 | 0.014 |
| supply sd 0.2 | tabular_q | lottery_10 | 5 | 0.634 | 0.004 | 0.005 | 0.011 | 0.008 |
| supply sd 0.2 | tabular_q | oracle | 5 | 0.645 | 0.007 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | tabular_q | pi | 5 | 0.643 | 0.006 | 0.000 | 0.002 | 0.001 |
| supply sd 0.2 | tabular_q | predictor | 5 | 0.645 | 0.007 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | tabular_q | random_order | 5 | 0.631 | 0.003 | 0.001 | 0.025 | 0.011 |
| supply sd 0.2 | value_network | batch10 | 5 | 0.633 | 0.005 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | value_network | fcfs | 5 | 0.542 | -0.004 | 0.000 | 0.362 | 0.011 |
| supply sd 0.2 | value_network | lottery_10 | 5 | 0.631 | 0.002 | 0.001 | 0.019 | 0.012 |
| supply sd 0.2 | value_network | oracle | 5 | 0.644 | 0.007 | 0.001 | 0.001 | 0.001 |
| supply sd 0.2 | value_network | pi | 5 | 0.643 | 0.006 | 0.002 | 0.003 | 0.002 |
| supply sd 0.2 | value_network | predictor | 5 | 0.645 | 0.007 | 0.000 | 0.001 | 0.001 |
| supply sd 0.2 | value_network | random_order | 5 | 0.631 | 0.002 | 0.002 | 0.027 | 0.013 |

## Block G: expiry and deterioration

700 rows in eps_eta.csv (mean, min and max over training seeds).

## Planner and surrogate

### Surrogate verification at new markets (best-response Q): predicted and simulated gain over FCFS of the recommended design

| unhealthy | risky | sr | eps | recommended | predicted_gain | simulated_gain | lowest_seed | highest_seed | seeds |
|---|---|---|---|---|---|---|---|---|---|
| 0.576 | 0.729 | 1.100 | 0.050 | lottery_0 | 0.246 | 0.316 | 0.315 | 0.316 | 3 |
| 0.671 | 0.150 | 0.406 | 0.383 | lottery_50 | 0.139 | 0.016 | 0.000 | 0.032 | 3 |
| 0.786 | 0.483 | 0.768 | 0.203 | lottery_0 | 0.132 | 0.220 | 0.220 | 0.221 | 3 |

### Planner: standard deviation of welfare (all) over 3 training seeds

| mechanism | sd_over_seeds_mean | sd_over_seeds_max | point_designs |
|---|---|---|---|
| batch | 0.009 | 0.093 | 10 |
| fcfs | 0.023 | 0.137 | 10 |
| lottery | 0.033 | 0.116 | 10 |
| oracle | 0.012 | 0.124 | 10 |
| pi | 0.010 | 0.048 | 10 |
| predictor | 0.041 | 0.139 | 10 |
| random_order | 0.013 | 0.058 | 10 |

### Planner: best design per point chosen at seed 1000, re-evaluated at seeds 3000, 5000

| points | welfare_at_selection_seed | welfare_at_other_seeds | overestimate |
|---|---|---|---|
| 10 | 0.557 | 0.552 | 0.005 |

### Yearly variability (supply sd 0.2, patient mix sd 0.3) against the stable market, same 120 markets, designs, agents and training seed

| agent | mechanism | markets | welfare_stable | welfare_varying | change | congested_stable | congested_varying |
|---|---|---|---|---|---|---|---|
| bandit | batch | 120 | 0.505 | 0.508 | 0.003 | 68.000 | 64.000 |
| bandit | fcfs | 120 | 0.416 | 0.416 | 0.000 | 117.000 | 117.000 |
| bandit | lottery | 89 | 0.529 | 0.536 | 0.007 | 36.000 | 32.000 |
| bandit | oracle | 120 | 0.514 | 0.523 | 0.009 | 57.000 | 52.000 |
| bandit | pi | 120 | 0.543 | 0.550 | 0.007 | 44.000 | 40.000 |
| bandit | predictor | 120 | 0.499 | 0.512 | 0.013 | 60.000 | 56.000 |
| bandit | random_order | 120 | 0.541 | 0.545 | 0.004 | 38.000 | 38.000 |
| best_response_q | batch | 120 | 0.450 | 0.479 | 0.029 | 100.000 | 81.000 |
| best_response_q | fcfs | 120 | 0.413 | 0.418 | 0.005 | 117.000 | 117.000 |
| best_response_q | lottery | 89 | 0.500 | 0.528 | 0.027 | 48.000 | 38.000 |
| best_response_q | oracle | 120 | 0.505 | 0.517 | 0.013 | 70.000 | 63.000 |
| best_response_q | pi | 120 | 0.524 | 0.526 | 0.002 | 49.000 | 51.000 |
| best_response_q | predictor | 120 | 0.434 | 0.442 | 0.008 | 104.000 | 101.000 |
| best_response_q | random_order | 120 | 0.544 | 0.560 | 0.016 | 38.000 | 31.000 |
| tabular_q | batch | 120 | 0.533 | 0.539 | 0.006 | 54.000 | 44.000 |
| tabular_q | fcfs | 120 | 0.470 | 0.497 | 0.027 | 92.000 | 78.000 |
| tabular_q | lottery | 89 | 0.551 | 0.566 | 0.015 | 27.000 | 22.000 |
| tabular_q | oracle | 120 | 0.569 | 0.574 | 0.004 | 28.000 | 26.000 |
| tabular_q | pi | 120 | 0.567 | 0.577 | 0.010 | 29.000 | 27.000 |
| tabular_q | predictor | 120 | 0.541 | 0.544 | 0.003 | 44.000 | 46.000 |
| tabular_q | random_order | 120 | 0.561 | 0.565 | 0.004 | 28.000 | 29.000 |
| value_network | batch | 120 | 0.536 | 0.539 | 0.004 | 54.000 | 45.000 |
| value_network | fcfs | 120 | 0.470 | 0.495 | 0.025 | 89.000 | 79.000 |
| value_network | lottery | 89 | 0.556 | 0.562 | 0.007 | 26.000 | 26.000 |
| value_network | oracle | 120 | 0.569 | 0.577 | 0.009 | 28.000 | 24.000 |
| value_network | pi | 120 | 0.557 | 0.572 | 0.015 | 34.000 | 26.000 |
| value_network | predictor | 120 | 0.535 | 0.540 | 0.005 | 53.000 | 48.000 |
| value_network | random_order | 120 | 0.551 | 0.571 | 0.020 | 35.000 | 25.000 |
| bandit | best design per market | 120 | 0.559 | 0.563 | 0.004 | nan | nan |
| best_response_q | best design per market | 120 | 0.567 | 0.579 | 0.012 | nan | nan |
| tabular_q | best design per market | 120 | 0.587 | 0.591 | 0.004 | nan | nan |
| value_network | best design per market | 120 | 0.587 | 0.591 | 0.004 | nan | nan |

### Planner: best mechanism family per context point (simulated welfare, all)

| agent | family | points |
|---|---|---|
| bandit | batch | 17 |
| bandit | lottery | 31 |
| bandit | oracle | 42 |
| bandit | pi | 13 |
| bandit | predictor | 17 |
| best_response_q | batch | 21 |
| best_response_q | lottery | 37 |
| best_response_q | oracle | 43 |
| best_response_q | pi | 18 |
| best_response_q | predictor | 1 |
| tabular_q | batch | 6 |
| tabular_q | lottery | 21 |
| tabular_q | oracle | 61 |
| tabular_q | pi | 14 |
| tabular_q | predictor | 18 |
| value_network | batch | 12 |
| value_network | lottery | 14 |
| value_network | oracle | 59 |
| value_network | pi | 15 |
| value_network | predictor | 20 |

### Surrogates of the gain over FCFS, CV grouped by context point

| agent | family | target | degree | lambda | cv_rmse | r2 | n |
|---|---|---|---|---|---|---|---|
| bandit | batch | gain_welfare_all | 2 | 0.100 | 0.077 | 0.445 | 471 |
| bandit | batch | gain_welfare_unhealthy | 2 | 0.100 | 0.094 | 0.579 | 471 |
| bandit | lottery | gain_welfare_all | 2 | 0.100 | 0.075 | 0.509 | 466 |
| bandit | lottery | gain_welfare_unhealthy | 2 | 0.100 | 0.093 | 0.672 | 466 |
| bandit | oracle | gain_welfare_all | 2 | 0.100 | 0.073 | 0.540 | 120 |
| bandit | oracle | gain_welfare_unhealthy | 3 | 0.100 | 0.125 | 0.621 | 120 |
| bandit | pi | gain_welfare_all | 2 | 0.100 | 0.077 | 0.538 | 120 |
| bandit | pi | gain_welfare_unhealthy | 3 | 0.001 | 0.099 | 0.759 | 120 |
| bandit | predictor | gain_welfare_all | 2 | 0.100 | 0.075 | 0.402 | 120 |
| bandit | predictor | gain_welfare_unhealthy | 2 | 0.100 | 0.146 | 0.396 | 120 |
| bandit | random_order | gain_welfare_all | 3 | 0.010 | 0.074 | 0.527 | 120 |
| bandit | random_order | gain_welfare_unhealthy | 2 | 0.010 | 0.081 | 0.734 | 120 |
| best_response_q | batch | gain_welfare_all | 3 | 1.000 | 0.076 | 0.189 | 471 |
| best_response_q | batch | gain_welfare_unhealthy | 3 | 0.100 | 0.101 | 0.254 | 471 |
| best_response_q | lottery | gain_welfare_all | 3 | 0.100 | 0.082 | 0.427 | 466 |
| best_response_q | lottery | gain_welfare_unhealthy | 3 | 0.100 | 0.125 | 0.441 | 466 |
| best_response_q | oracle | gain_welfare_all | 3 | 0.010 | 0.074 | 0.558 | 120 |
| best_response_q | oracle | gain_welfare_unhealthy | 3 | 0.010 | 0.105 | 0.823 | 120 |
| best_response_q | pi | gain_welfare_all | 2 | 0.100 | 0.098 | 0.262 | 120 |
| best_response_q | pi | gain_welfare_unhealthy | 2 | 0.100 | 0.166 | 0.406 | 120 |
| best_response_q | predictor | gain_welfare_all | 1 | 1.000 | 0.066 | 0.022 | 120 |
| best_response_q | predictor | gain_welfare_unhealthy | 2 | 1.000 | 0.146 | 0.103 | 120 |
| best_response_q | random_order | gain_welfare_all | 2 | 0.100 | 0.067 | 0.597 | 120 |
| best_response_q | random_order | gain_welfare_unhealthy | 2 | 0.010 | 0.085 | 0.688 | 120 |
| tabular_q | batch | gain_welfare_all | 1 | 0.100 | 0.084 | 0.155 | 471 |
| tabular_q | batch | gain_welfare_unhealthy | 1 | 0.100 | 0.123 | 0.194 | 471 |
| tabular_q | lottery | gain_welfare_all | 1 | 0.100 | 0.092 | 0.145 | 466 |
| tabular_q | lottery | gain_welfare_unhealthy | 1 | 0.100 | 0.138 | 0.176 | 466 |
| tabular_q | oracle | gain_welfare_all | 1 | 0.100 | 0.089 | 0.232 | 120 |
| tabular_q | oracle | gain_welfare_unhealthy | 2 | 0.100 | 0.145 | 0.324 | 120 |
| tabular_q | pi | gain_welfare_all | 1 | 0.100 | 0.092 | 0.235 | 120 |
| tabular_q | pi | gain_welfare_unhealthy | 1 | 0.100 | 0.149 | 0.273 | 120 |
| tabular_q | predictor | gain_welfare_all | 1 | 1.000 | 0.105 | -0.003 | 120 |
| tabular_q | predictor | gain_welfare_unhealthy | 1 | 1.000 | 0.179 | 0.038 | 120 |
| tabular_q | random_order | gain_welfare_all | 1 | 0.100 | 0.092 | 0.140 | 120 |
| tabular_q | random_order | gain_welfare_unhealthy | 3 | 1.000 | 0.133 | 0.247 | 120 |
| value_network | batch | gain_welfare_all | 2 | 0.100 | 0.085 | 0.179 | 471 |
| value_network | batch | gain_welfare_unhealthy | 2 | 0.100 | 0.110 | 0.386 | 471 |
| value_network | lottery | gain_welfare_all | 1 | 1.000 | 0.100 | 0.078 | 466 |
| value_network | lottery | gain_welfare_unhealthy | 2 | 0.100 | 0.134 | 0.286 | 466 |
| value_network | oracle | gain_welfare_all | 3 | 1.000 | 0.093 | 0.194 | 120 |
| value_network | oracle | gain_welfare_unhealthy | 3 | 1.000 | 0.146 | 0.345 | 120 |
| value_network | pi | gain_welfare_all | 1 | 0.100 | 0.101 | 0.144 | 120 |
| value_network | pi | gain_welfare_unhealthy | 3 | 1.000 | 0.151 | 0.371 | 120 |
| value_network | predictor | gain_welfare_all | 3 | 1.000 | 0.123 | 0.117 | 120 |
| value_network | predictor | gain_welfare_unhealthy | 3 | 1.000 | 0.168 | 0.325 | 120 |
| value_network | random_order | gain_welfare_all | 1 | 0.100 | 0.100 | 0.082 | 120 |
| value_network | random_order | gain_welfare_unhealthy | 3 | 1.000 | 0.130 | 0.378 | 120 |

### FCFS excess risky discards (vs the best design at the point) by capacity s + r

| agent | (0.399, 0.6] | (0.6, 0.8] | (0.8, 1.0] | (1.0, 1.2] |
|---|---|---|---|---|
| bandit | 0.916 | 0.912 | 0.553 | 0.281 |
| best_response_q | 0.966 | 0.900 | 0.724 | 0.384 |
| tabular_q | 0.756 | 0.717 | 0.578 | 0.287 |
| value_network | 0.604 | 0.713 | 0.682 | 0.297 |

### Constrained lottery optimum: largest m (excess discards <= 5%, unhealthy welfare within 0.01 of the best)

| agent | m_star | points |
|---|---|---|
| bandit | 0.000 | 37 |
| bandit | 10.000 | 10 |
| bandit | 25.000 | 3 |
| bandit | 50.000 | 7 |
| best_response_q | 0.000 | 43 |
| best_response_q | 10.000 | 2 |
| best_response_q | 25.000 | 2 |
| best_response_q | 50.000 | 7 |
| tabular_q | 0.000 | 32 |
| tabular_q | 10.000 | 5 |
| tabular_q | 25.000 | 6 |
| tabular_q | 50.000 | 10 |
| value_network | 0.000 | 32 |
| value_network | 10.000 | 9 |
| value_network | 25.000 | 4 |
| value_network | 50.000 | 6 |

### Naive vs adaptive planner per agent: same choice (share of points), welfare lost by the naive choice (mean, worst), naive expected minus actual

| agent | frozen_from | points | same_choice | mean_loss | worst_loss | naive_minus_actual |
|---|---|---|---|---|---|---|
| bandit | batch10 | 120 | 0.542 | 0.026 | 0.321 | 0.021 |
| bandit | lottery_10 | 117 | 0.718 | 0.006 | 0.225 | -0.006 |
| best_response_q | batch10 | 120 | 0.392 | 0.024 | 0.312 | 0.009 |
| best_response_q | fcfs | 40 | 0.225 | 0.104 | 0.342 | -0.028 |
| best_response_q | lottery_10 | 117 | 0.684 | 0.017 | 0.347 | -0.020 |
| tabular_q | batch10 | 120 | 0.750 | 0.013 | 0.347 | 0.011 |
| tabular_q | lottery_10 | 117 | 0.761 | 0.010 | 0.301 | 0.000 |
| value_network | batch10 | 120 | 0.675 | 0.009 | 0.323 | 0.009 |
| value_network | lottery_10 | 117 | 0.744 | 0.014 | 0.297 | 0.009 |

## Refused cells

0 cell files not made by commit ['8e09b0a'] with a clean tree (not used).

