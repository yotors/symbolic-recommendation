;; Exact sufficient statistics for compressed opportunity cells.
(= (counted-add ($p $n) ($a $b)) ((+ $p $a) (+ $n $b)))
(= (counted-sum $rows) (foldl-atom $rows (0 0) counted-add))
(= (counted-calibrate $id $matched $population $depth $k)
  (let* ((($positive $negative) (counted-sum $matched))
         (($total-positive $total-negative) (counted-sum $population)))
    (recommendation-calibration-from-counts $id $positive
      (+ $positive $negative) (+ $total-positive $total-negative)
      $total-positive $depth $k)))
