;; Mirrors the pinned PeTTaChainer batch runner but retains the remaining
;; agenda and actual expansion count. Beam pruning is disabled by the caller,
;; so an empty agenda means this search was not shortened by that beam.
;; A proof-ID counter is exposed separately; it is not a derivation budget.
(= (scoring-chainer-with-status $steps $goals)
   (let*
      (($_clear (foreach-flat remove-all-atoms (&goal &goal_lookup &goal_waiter &aggregate &aggregate_search_budget &aggregate_forward_approx &proof &proof_parent &proof_invalidated_epoch &proof_live_cache &goal_live_cache &proof_static_live &proof_superseded)))
       ($_reset (foreach-flat (|-> ($key) (change-state! $key 0)) (bwd_gid bwd_pid bwd_live_epoch)))
       ($root-gids (map-flat (|-> ($goal) (ensure-goal-at-depth $goal 0)) $goals))
       ($scheduled-root-gids (list_to_set $root-gids))
       ($_root-count (change-state! bwd_root_count (length $scheduled-root-gids)))
       ($agenda0 (schedule-root-goals-heap (empty_heap) $scheduled-root-gids))
       ($search-result (chainer-first-or (data 0 $agenda0)
          (collapse (once (if (<= $steps 0) (data 0 $agenda0)
                                (search-agenda-heap $steps $agenda0))))))
       (($steps-left $agenda1) $search-result)
       ($_harvest (harvest-base-rates))
       ($_empty (harvest-complete-member-inheritance-empty-caches!))
       ($results (map-flat (|-> ($root-gid)
          (data $root-gid (chainer-first-or () (collapse (once (root-goal-results $root-gid)))))) $root-gids)))
      ((if (<= $steps 0) 0 (- $steps $steps-left)) (heap_size $agenda1) (get-state bwd_pid) $results)))

(= (scoring-query-many-checked $steps $kb $statements)
  (let*
    (($indexed (index-queries-from 0 $statements))
     ($compiled (foldr-flat append-indexed-compiled-queries () (map-flat (compile-indexed-query $kb) $indexed)))
     ($compiled-indices (list_to_set (map-flat
       (|-> ((indexed-compiled-query $index $_query)) $index) $compiled)))
     ($_clear (clear-temp-query-adds))
     ($adds (list_to_set (foldr-flat append-runtime-additions () (map-flat
       (|-> ((indexed-compiled-query $_index (compiled-query $_goal $query-adds))) $query-adds) $compiled))))
     ($_inject (collapse (once (inject-compiled-adds $adds))))
     ($goals (map-flat (|-> ((indexed-compiled-query $_index (compiled-query $goal $_adds)))
                (typed-runtime-premise $goal)) $compiled))
     ($old-pruning (bounded-agenda-pruning?))
     ($_disable (set-bounded-agenda-pruning false))
     (($used $pending $_before-output $root-results) (scoring-chainer-with-status $steps $goals))
     ($_restore (set-bounded-agenda-pruning $old-pruning))
     ($runtime-results (map-flat chainer-run-results $root-results))
     ($indexed-results (attach-indexed-runtime-results $compiled $runtime-results))
     ($rows (foldr-flat append-query-batch-results () (map-flat indexed-query-result-rows $indexed-results)))
     ($proof-nodes (get-state bwd_pid))
     ($_clear-after (clear-temp-query-adds))
     ($output (cons (query-status $used $pending $proof-nodes $compiled-indices) $rows)))
   (superpose $output)))
