;; Deterministic bucketing of the selected history. The evidence itself is
;; supplied by a separate PeTTa statement containing the original facts.
(= (recommendation-topic-count $topic ()) 0)
(= (recommendation-topic-count $topic (cons $head $tail))
   (+ (if (== $topic $head) 1 0) (recommendation-topic-count $topic $tail)))

(= (recommendation-affinity $topic $history)
   (let* (($count (recommendation-topic-count $topic $history))
          ($size (length $history)))
     (if (== $count 0) "none"
       (if (< (* 10 $count) $size) "low"
         (if (< (* 10 $count) (* 3 $size)) "medium" "high")))))

(= (recommendation-affinity-comparison $left $right $history)
   (let* (($left-level (recommendation-affinity $left $history))
          ($right-level (recommendation-affinity $right $history)))
     (if (== $left-level $right-level) "equal"
       (if (> (recommendation-topic-count $left $history)
              (recommendation-topic-count $right $history)) "left" "right"))))
