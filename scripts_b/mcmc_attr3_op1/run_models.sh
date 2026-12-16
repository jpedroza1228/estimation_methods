#!/bin/bash

# run the following code in terminal

# chmod +x run_models.sh

# caffeinate -i ./run_models.sh



# List your .qmd files in order

FILES=(
    # "scripts_b/mcmc/dina_no_testlet_attr5/informative_prior/quiz_dina_no_testlet_priors_attr5.qmd"
    # "scripts_b/mcmc/dino_no_testlet_attr5/informative_prior/quiz_dino_no_testlet_priors_attr5.qmd"
    # "scripts_b/mcmc/rdina_no_testlet_attr5/informative_prior/quiz_rdina_no_testlet_priors_attr5.qmd"
    # "scripts_b/mcmc/rdino_no_testlet_attr5/informative_prior/quiz_rdino_no_testlet_priors_attr5.qmd"
    # "scripts_b/mcmc/dina_no_testlet_attr5/uniform_prior/quiz_dina_no_testlet_attr5.qmd"
    "scripts_b/mcmc/dino_no_testlet_attr5/uniform_prior/quiz_dino_no_testlet_attr5.qmd"
    "scripts_b/mcmc/rdina_no_testlet_attr5/uniform_prior/quiz_rdina_no_testlet_attr5.qmd"
    "scripts_b/mcmc/rdino_no_testlet_attr5/uniform_prior/quiz_rdino_no_testlet_attr5.qmd"
)


for f in "${FILES[@]}"; do
  echo "========================================"
  echo "Starting: $f at $(date)"
  echo "========================================"

  quarto render "$f"

  if [ $? -eq 0 ]; then
    echo "SUCCESS: $f finished at $(date)"
  else
    echo "FAILED: $f at $(date)" >> failed_models.log
  fi
done

echo "All done!"
