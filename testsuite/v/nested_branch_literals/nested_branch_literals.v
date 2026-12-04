probe
{
  check(value: i32, outer: bool, inner: bool): bool
  {
    var limit = 0;
    if outer
    {
      if inner { limit = 1 }
    }
    value == limit
  }
}

main(): none
{
  if !probe::check(1, true, true) { ffi::exit_code(1) }
}
