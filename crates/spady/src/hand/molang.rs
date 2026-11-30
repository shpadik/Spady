//! A small Molang evaluator, enough to read the expressions that appear in
//! Bedrock animation files.
//!
//! Animations are not just numbers: a keyframe can be
//! `"math.cos(query.anim_time * 180) * 10"` instead of a constant. Evaluating
//! that string every frame would be wasteful and fragile, so each expression is
//! parsed once, at load time, into an [`Expr`] tree. After that, playing an
//! animation is arithmetic on floats.
//!
//! The supported subset is deliberately small - numbers, `query.*` values,
//! `math.*` functions, the four arithmetic operators, comparisons and the
//! `condition ? a : b` form. Anything else fails at parse time, and the caller
//! substitutes a constant and logs it, rather than silently animating to zero.
//!
//! # Example
//!
//! ```
//! use spady::hand::molang::{Context, Expr};
//!
//! let expr = Expr::parse("math.cos(query.anim_time * 180) * 10").unwrap();
//! let value = expr.eval(&Context::at_time(0.0));
//! assert!((value - 10.0).abs() < 1e-3);
//! ```

/// Values an expression can read while a frame is being animated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Context {
    /// Seconds since the clip started playing.
    pub anim_time: f32,
    /// Seconds since the entity was created.
    pub life_time: f32,
    /// Whether the player is moving horizontally.
    pub is_moving: bool,
    /// Whether the player is holding the sneak control.
    pub is_sneaking: bool,
    /// Whether the player is standing on a block.
    pub is_on_ground: bool,
    /// Progress through a swing, `0..1`; `variable.attack_time`.
    pub attack_time: f32,
    /// Blocks walked, which is what the hand bob is phased against;
    /// `query.walk_distance`.
    pub walk_distance: f32,
    /// Whether view bobbing is on, as `variable.hand_bob`.
    pub hand_bob: f32,
    /// How much the held item rotates with the arm;
    /// `variable.first_person_item_rotation_factor`.
    pub item_rotation_factor: f32,
}

impl Context {
    /// A context with only `anim_time` set.
    #[must_use]
    pub fn at_time(anim_time: f32) -> Self {
        Self {
            anim_time,
            life_time: anim_time,
            is_moving: false,
            is_sneaking: false,
            is_on_ground: true,
            attack_time: 0.0,
            walk_distance: 0.0,
            hand_bob: 0.0,
            item_rotation_factor: 1.0,
        }
    }
}

/// A `math.*` function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    Sin,
    Cos,
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Round,
    Mod,
    Pow,
    Clamp,
}

impl Func {
    fn apply(self, args: &[f32]) -> Option<f32> {
        let arg = |index: usize| args.get(index).copied();
        match self {
            Self::Sin => Some(arg(0)?.to_radians().sin()),
            Self::Cos => Some(arg(0)?.to_radians().cos()),
            Self::Abs => Some(arg(0)?.abs()),
            Self::Sqrt => Some(arg(0)?.max(0.0).sqrt()),
            Self::Floor => Some(arg(0)?.floor()),
            Self::Ceil => Some(arg(0)?.ceil()),
            Self::Round => Some(arg(0)?.round()),
            Self::Mod => Some(arg(0)? % arg(1)?),
            Self::Pow => Some(arg(0)?.powf(arg(1)?)),
            Self::Clamp => Some(arg(0)?.clamp(arg(1)?, arg(2)?)),
        }
    }
}

/// A value read from the entity rather than from the expression itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    AnimTime,
    LifeTime,
    IsMoving,
    IsSneaking,
    IsOnGround,
    AttackTime,
    WalkDistance,
    HandBob,
    ItemRotationFactor,
}

/// A binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Equal,
    NotEqual,
}

impl Op {
    fn apply(self, left: f32, right: f32) -> f32 {
        let truth = |value: bool| if value { 1.0 } else { 0.0 };
        match self {
            Self::Add => left + right,
            Self::Sub => left - right,
            Self::Mul => left * right,
            Self::Div => left / right,
            Self::Less => truth(left < right),
            Self::LessOrEqual => truth(left <= right),
            Self::Greater => truth(left > right),
            Self::GreaterOrEqual => truth(left >= right),
            Self::Equal => truth((left - right).abs() < 1e-6),
            Self::NotEqual => truth((left - right).abs() >= 1e-6),
        }
    }
}

/// A parsed Molang expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A literal number.
    Const(f32),
    /// A value from the [`Context`].
    Query(Query),
    /// Unary minus.
    Neg(Box<Self>),
    /// Logical not, which yields 1 or 0.
    Not(Box<Self>),
    /// `left op right`.
    Binary(Op, Box<Self>, Box<Self>),
    /// `func(args...)`.
    Call(Func, Vec<Self>),
    /// `condition ? then : otherwise`.
    Ternary(Box<Self>, Box<Self>, Box<Self>),
}

impl Expr {
    /// Parses `source` into a tree.
    ///
    /// # Errors
    ///
    /// Returns a readable message when the text is empty, has a syntax error, or
    /// uses a name this evaluator does not know.
    pub fn parse(source: &str) -> Result<Self, String> {
        let mut parser = Parser {
            bytes: source.as_bytes(),
            position: 0,
        };
        let expr = parser.ternary()?;
        parser.skip_space();
        if parser.position < parser.bytes.len() {
            return Err(format!(
                "unexpected {:?} at byte {} of {source:?}",
                &source[parser.position..],
                parser.position
            ));
        }
        Ok(expr)
    }

    /// Parses `source`, or returns `fallback` and logs the problem.
    ///
    /// Used for keyframes, where one unparseable expression should not stop the
    /// hand from drawing; the log line names the expression so it can be fixed.
    #[must_use]
    pub fn parse_or(source: &str, fallback: f32) -> Self {
        match Self::parse(source) {
            Ok(expr) => expr,
            Err(error) => {
                log::warn!("Molang {source:?}: {error}; using {fallback}");
                Self::Const(fallback)
            }
        }
    }

    /// Evaluates the tree for one frame.
    #[must_use]
    pub fn eval(&self, context: &Context) -> f32 {
        match self {
            Self::Const(value) => *value,
            Self::Query(query) => match query {
                Query::AnimTime => context.anim_time,
                Query::LifeTime => context.life_time,
                Query::IsMoving => f32::from(u8::from(context.is_moving)),
                Query::IsSneaking => f32::from(u8::from(context.is_sneaking)),
                Query::IsOnGround => f32::from(u8::from(context.is_on_ground)),
                Query::AttackTime => context.attack_time,
                Query::WalkDistance => context.walk_distance,
                Query::HandBob => context.hand_bob,
                Query::ItemRotationFactor => context.item_rotation_factor,
            },
            Self::Neg(inner) => -inner.eval(context),
            Self::Not(inner) => f32::from(u8::from(inner.eval(context) == 0.0)),
            Self::Binary(op, left, right) => op.apply(left.eval(context), right.eval(context)),
            Self::Call(func, args) => {
                let values: Vec<f32> = args.iter().map(|arg| arg.eval(context)).collect();
                func.apply(&values).unwrap_or(0.0)
            }
            Self::Ternary(condition, then, otherwise) => {
                if condition.eval(context) != 0.0 {
                    then.eval(context)
                } else {
                    otherwise.eval(context)
                }
            }
        }
    }

    /// Whether the expression reads anything that changes while a clip plays.
    ///
    /// A conditional that depends only on `query.is_moving` is resolved once, at
    /// load time, instead of being re-evaluated every frame.
    #[must_use]
    pub fn is_constant(&self) -> bool {
        match self {
            Self::Const(_) => true,
            Self::Query(Query::IsMoving | Query::IsSneaking | Query::IsOnGround) => true,
            Self::Query(
                Query::AnimTime
                | Query::LifeTime
                | Query::AttackTime
                | Query::WalkDistance
                | Query::HandBob
                | Query::ItemRotationFactor,
            ) => false,
            Self::Neg(inner) | Self::Not(inner) => inner.is_constant(),
            Self::Binary(_, left, right) => left.is_constant() && right.is_constant(),
            Self::Call(_, args) => args.iter().all(Self::is_constant),
            Self::Ternary(condition, then, otherwise) => {
                condition.is_constant() && then.is_constant() && otherwise.is_constant()
            }
        }
    }
}

/// Whether a dotted name is a variable rather than a typo.
fn is_variable_name(name: &str) -> bool {
    ["variable.", "query.", "q.", "context.", "temp."]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// Recursive-descent parser over the source bytes.
struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Parser<'_> {
    fn skip_space(&mut self) {
        while let Some(byte) = self.bytes.get(self.position) {
            if byte.is_ascii_whitespace() {
                self.position += 1;
            } else {
                break;
            }
        }
    }

    /// Consumes `text` if it is next, ignoring leading whitespace.
    fn eat(&mut self, text: &str) -> bool {
        self.skip_space();
        if self.bytes[self.position..].starts_with(text.as_bytes()) {
            self.position += text.len();
            true
        } else {
            false
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_space();
        self.bytes.get(self.position).copied()
    }

    fn ternary(&mut self) -> Result<Expr, String> {
        let condition = self.comparison()?;
        if !self.eat("?") {
            return Ok(condition);
        }
        let then = self.ternary()?;
        if !self.eat(":") {
            return Err("expected ':' in a conditional expression".to_string());
        }
        let otherwise = self.ternary()?;
        Ok(Expr::Ternary(
            Box::new(condition),
            Box::new(then),
            Box::new(otherwise),
        ))
    }

    fn comparison(&mut self) -> Result<Expr, String> {
        let mut left = self.sum()?;
        loop {
            let op = if self.eat("<=") {
                Op::LessOrEqual
            } else if self.eat(">=") {
                Op::GreaterOrEqual
            } else if self.eat("==") {
                Op::Equal
            } else if self.eat("!=") {
                Op::NotEqual
            } else if self.eat("<") {
                Op::Less
            } else if self.eat(">") {
                Op::Greater
            } else {
                return Ok(left);
            };
            let right = self.sum()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
    }

    fn sum(&mut self) -> Result<Expr, String> {
        let mut left = self.product()?;
        loop {
            // A leading '-' on a number is unary minus, not subtraction, and is
            // handled by `unary`.
            let op = if self.eat("+") {
                Op::Add
            } else if self.eat("-") {
                Op::Sub
            } else {
                return Ok(left);
            };
            let right = self.product()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
    }

    fn product(&mut self) -> Result<Expr, String> {
        let mut left = self.unary()?;
        loop {
            let op = if self.eat("*") {
                Op::Mul
            } else if self.eat("/") {
                Op::Div
            } else {
                return Ok(left);
            };
            let right = self.unary()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
    }

    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat("-") {
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        if self.eat("!") {
            return Ok(Expr::Not(Box::new(self.unary()?)));
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expr, String> {
        if self.eat("(") {
            let inner = self.ternary()?;
            if !self.eat(")") {
                return Err("expected ')'".to_string());
            }
            return Ok(inner);
        }

        let Some(byte) = self.peek() else {
            return Err("expected a value, found the end of the expression".to_string());
        };
        if byte.is_ascii_digit() || byte == b'.' {
            return self.number();
        }

        let name = self.identifier()?;
        if self.eat("(") {
            let mut args = Vec::new();
            if !self.eat(")") {
                loop {
                    args.push(self.ternary()?);
                    if self.eat(")") {
                        break;
                    }
                    if !self.eat(",") {
                        return Err(format!("expected ',' or ')' in the call to {name}"));
                    }
                }
            }
            let func = match name.as_str() {
                "math.sin" => Func::Sin,
                "math.cos" => Func::Cos,
                "math.abs" => Func::Abs,
                "math.sqrt" => Func::Sqrt,
                "math.floor" => Func::Floor,
                "math.ceil" => Func::Ceil,
                "math.round" => Func::Round,
                "math.mod" => Func::Mod,
                "math.pow" => Func::Pow,
                "math.clamp" => Func::Clamp,
                other => return Err(format!("unknown function {other}")),
            };
            return Ok(Expr::Call(func, args));
        }

        let query = match name.as_str() {
            "query.anim_time" | "q.anim_time" | "variable.anim_time" => Query::AnimTime,
            "query.life_time" | "q.life_time" | "variable.life_time" => Query::LifeTime,
            "query.is_moving" | "q.is_moving" => Query::IsMoving,
            "query.is_sneaking" | "q.is_sneaking" => Query::IsSneaking,
            "query.is_on_ground" | "q.is_on_ground" => Query::IsOnGround,
            // The three variables Mojang's first-person arm animation is built
            // from. Without them the swing and the walk bob would both be still.
            "variable.attack_time" | "q.attack_time" => Query::AttackTime,
            "query.walk_distance" | "q.walk_distance" => Query::WalkDistance,
            "variable.hand_bob" | "q.hand_bob" => Query::HandBob,
            "variable.first_person_item_rotation_factor"
            | "q.first_person_item_rotation_factor" => Query::ItemRotationFactor,
            "math.pi" => return Ok(Expr::Const(std::f32::consts::PI)),
            "true" => return Ok(Expr::Const(1.0)),
            "false" => return Ok(Expr::Const(0.0)),
            // Molang reads a variable the game never set as zero, and vanilla's
            // hand file is full of them (`variable.map_angle`,
            // `variable.is_using_vr`, ...). Treating those as zero is what lets a
            // real Mojang file load instead of failing expression by expression.
            other if is_variable_name(other) => return Ok(Expr::Const(0.0)),
            other => return Err(format!("unknown name {other}")),
        };
        Ok(Expr::Query(query))
    }

    fn number(&mut self) -> Result<Expr, String> {
        self.skip_space();
        let start = self.position;
        while let Some(byte) = self.bytes.get(self.position) {
            if byte.is_ascii_digit() || *byte == b'.' {
                self.position += 1;
            } else {
                break;
            }
        }
        // Scientific notation, as Molang files occasionally use `1e-3`.
        if matches!(self.bytes.get(self.position), Some(b'e' | b'E')) {
            self.position += 1;
            if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
                self.position += 1;
            }
            while self
                .bytes
                .get(self.position)
                .is_some_and(u8::is_ascii_digit)
            {
                self.position += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position])
            .map_err(|error| format!("number is not UTF-8: {error}"))?;
        text.parse::<f32>()
            .map(Expr::Const)
            .map_err(|error| format!("{text:?} is not a number: {error}"))
    }

    fn identifier(&mut self) -> Result<String, String> {
        self.skip_space();
        let start = self.position;
        while let Some(byte) = self.bytes.get(self.position) {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.') {
                self.position += 1;
            } else {
                break;
            }
        }
        if start == self.position {
            return Err(format!(
                "expected a name at byte {}, found {:?}",
                self.position,
                String::from_utf8_lossy(&self.bytes[self.position..self.position + 1])
            ));
        }
        String::from_utf8(self.bytes[start..self.position].to_vec())
            .map_err(|error| format!("name is not UTF-8: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(source: &str, context: Context) -> f32 {
        Expr::parse(source)
            .unwrap_or_else(|error| panic!("{source:?} failed to parse: {error}"))
            .eval(&context)
    }

    #[test]
    fn arithmetic_follows_the_usual_precedence() {
        let context = Context::at_time(0.0);
        assert_eq!(eval("1 + 2 * 3", context), 7.0);
        assert_eq!(eval("(1 + 2) * 3", context), 9.0);
        assert_eq!(eval("-4 + 1", context), -3.0);
        assert_eq!(eval("7 / 2", context), 3.5);
        assert_eq!(eval("1.5e2", context), 150.0);
    }

    #[test]
    fn animation_time_drives_the_wave_functions() {
        let quarter = 0.25_f32;
        assert!((eval("math.cos(query.anim_time * 360)", Context::at_time(quarter))).abs() < 1e-5);
        assert!(
            (eval("math.sin(query.anim_time * 360)", Context::at_time(quarter)) - 1.0).abs() < 1e-5
        );
        assert!((eval("math.sin(90)", Context::at_time(0.0)) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn conditions_resolve_to_one_or_zero() {
        let moving = Context {
            is_moving: true,
            ..Context::at_time(0.0)
        };
        assert_eq!(eval("query.is_moving ? 10 : 0", moving), 10.0);
        assert_eq!(eval("query.is_moving ? 10 : 0", Context::at_time(0.0)), 0.0);
        assert_eq!(eval("!query.is_moving", moving), 0.0);
        assert_eq!(eval("!query.is_moving", Context::at_time(0.0)), 1.0);
        assert_eq!(eval("query.anim_time > 1", Context::at_time(2.0)), 1.0);
    }

    #[test]
    fn math_helpers_behave() {
        let context = Context::at_time(0.0);
        assert_eq!(eval("math.abs(-3)", context), 3.0);
        assert_eq!(eval("math.floor(2.7)", context), 2.0);
        assert_eq!(eval("math.ceil(2.1)", context), 3.0);
        assert_eq!(eval("math.clamp(5, 0, 2)", context), 2.0);
        assert_eq!(eval("math.pow(2, 10)", context), 1024.0);
        assert!((eval("math.pi", context) - std::f32::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn a_broken_expression_falls_back_instead_of_panicking() {
        let expr = Expr::parse_or("math.nope(1)", 4.0);
        assert_eq!(expr, Expr::Const(4.0));
        assert!(Expr::parse("1 +").is_err());
        assert!(Expr::parse("").is_err());
        assert!(Expr::parse("(1").is_err());
    }

    #[test]
    fn unset_variables_read_as_zero() {
        // Exactly the shape of Mojang's first-person attack channel.
        let expr = Expr::parse(
            "math.sin(variable.first_person_item_rotation_factor * variable.attack_time * 112.0) * -60.0",
        )
        .unwrap();
        let context = Context {
            attack_time: 0.5,
            ..Context::at_time(0.0)
        };
        // sin(1 * 0.5 * 112 degrees), i.e. sin(56) = 0.829, times -60.
        let value = expr.eval(&context);
        assert!((value + 49.75).abs() < 0.5, "{value}");

        // An unknown variable is zero, matching Molang, rather than an error.
        assert_eq!(eval("variable.map_angle * 90", context), 0.0);
        assert_eq!(eval("query.walk_distance", context), 0.0);
        // A misspelled function is still a mistake and still fails to parse.
        assert!(Expr::parse("mth.sin(1)").is_err());
    }

    #[test]
    fn the_walk_bob_is_phased_by_walk_distance() {
        let context = Context {
            walk_distance: 0.5,
            hand_bob: 1.0,
            ..Context::at_time(0.0)
        };
        // sin(-0.5 * 180) = sin(-90) = -1, times 9.75.
        let value = eval(
            "math.sin(-query.walk_distance * 180.0) * variable.hand_bob * 9.75",
            context,
        );
        assert!((value + 9.75).abs() < 1e-3, "{value}");
    }

    #[test]
    fn only_time_dependent_expressions_are_marked_dynamic() {
        assert!(Expr::parse("query.anim_time * 2").unwrap().is_constant() == false);
        assert!(Expr::parse("query.is_moving ? 1 : 2")
            .unwrap()
            .is_constant());
        assert!(Expr::parse("1 + 2").unwrap().is_constant());
    }
}
