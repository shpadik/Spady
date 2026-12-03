//! The player's inventory: 36 slots, the first nine of which are the hotbar.
//!
//! Slot numbering follows Bedrock's player container: `0..9` is the hotbar,
//! `9..36` the three rows of the main grid. The selected hotbar slot is what
//! the hand holds.
//!
//! Touch handling is Bedrock's pocket behaviour: the first tap on a filled
//! slot picks its stack up (the slot is highlighted while it waits), the next
//! tap drops it into the tapped slot (merging into a stack of the same item,
//! or swapping with a different one), and tapping the picked-up slot again
//! puts it back. Nothing is ever lost: a stack is either in a slot or held,
//! and closing the screen returns a held stack to the first free slot.

/// Number of hotbar slots.
pub const HOTBAR_SLOTS: usize = 9;

/// Number of slots in the main grid above the hotbar.
pub const GRID_SLOTS: usize = 27;

/// Every slot the player has.
pub const SLOTS: usize = HOTBAR_SLOTS + GRID_SLOTS;

/// Largest stack of one item.
pub const MAX_STACK: u8 = 64;

/// Something that can sit in a slot.
///
/// Only blocks exist so far, identified by the same small ids the mesher and
/// the terrain shader use, so the icon, the hand and the world agree on the
/// colour of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Item {
    /// A placeable block, by the world's block id.
    Block(u16),
}

impl Item {
    /// Display name, as Bedrock's English item names.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Item::Block(1) => "Stone",
            Item::Block(2) => "Dirt",
            Item::Block(3) => "Grass Block",
            Item::Block(4) => "Water",
            Item::Block(_) => "Block",
        }
    }

    /// The block id this item draws as, in the inventory and in the hand.
    #[must_use]
    pub fn block_id(self) -> u16 {
        match self {
            Item::Block(id) => id,
        }
    }
}

/// An item and how many of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemStack {
    pub item: Item,
    /// Always `1..=MAX_STACK`.
    pub count: u8,
}

impl ItemStack {
    #[must_use]
    pub fn new(item: Item, count: u8) -> Self {
        Self {
            item,
            count: count.clamp(1, MAX_STACK),
        }
    }
}

/// The player's 36 slots, the selected hotbar slot and a picked-up stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inventory {
    slots: [Option<ItemStack>; SLOTS],
    selected: usize,
    /// The slot whose stack the last tap picked up, waiting for a drop target.
    picked: Option<usize>,
}

impl Default for Inventory {
    fn default() -> Self {
        Self {
            slots: [None; SLOTS],
            selected: 0,
            picked: None,
        }
    }
}

impl Inventory {
    /// What a new player starts with: one full stack of every block the world
    /// can show, in the first hotbar slots.
    #[must_use]
    pub fn starter() -> Self {
        let mut inventory = Self::default();
        for (slot, id) in [1_u16, 2, 3, 4].into_iter().enumerate() {
            inventory.slots[slot] = Some(ItemStack::new(Item::Block(id), MAX_STACK));
        }
        inventory
    }

    #[must_use]
    pub fn slot(&self, index: usize) -> Option<ItemStack> {
        self.slots.get(index).copied().flatten()
    }

    pub fn set_slot(&mut self, index: usize, stack: Option<ItemStack>) {
        if let Some(slot) = self.slots.get_mut(index) {
            *slot = stack;
        }
    }

    /// The selected hotbar slot, `0..HOTBAR_SLOTS`.
    #[must_use]
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// Selects a hotbar slot; anything out of range is ignored.
    pub fn select(&mut self, index: usize) {
        if index < HOTBAR_SLOTS {
            self.selected = index;
        }
    }

    /// Moves the selection by `steps`, wrapping like a mouse wheel does.
    pub fn scroll(&mut self, steps: i32) {
        let n = HOTBAR_SLOTS as i32;
        self.selected = (self.selected as i32 + steps).rem_euclid(n) as usize;
    }

    /// What the hand holds.
    #[must_use]
    pub fn held(&self) -> Option<ItemStack> {
        self.slot(self.selected)
    }

    /// The slot waiting for a drop target, if any.
    #[must_use]
    pub fn picked(&self) -> Option<usize> {
        self.picked
    }

    /// One tap on a slot of the inventory screen.
    pub fn tap(&mut self, index: usize) {
        if index >= SLOTS {
            return;
        }
        let Some(from) = self.picked else {
            if self.slots[index].is_some() {
                self.picked = Some(index);
            }
            return;
        };
        self.picked = None;
        if from == index {
            return;
        }
        match (self.slots[from], self.slots[index]) {
            (Some(moving), Some(target)) if moving.item == target.item => {
                let room = MAX_STACK - target.count;
                let moved = room.min(moving.count);
                self.slots[index] = Some(ItemStack::new(target.item, target.count + moved));
                self.slots[from] = (moving.count > moved)
                    .then(|| ItemStack::new(moving.item, moving.count - moved));
            }
            _ => self.slots.swap(from, index),
        }
    }

    /// Drops a pending pick-up, as closing the screen does. The stack never
    /// left its slot, so nothing moves.
    pub fn cancel_pick(&mut self) {
        self.picked = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total(inventory: &Inventory) -> u32 {
        (0..SLOTS)
            .filter_map(|i| inventory.slot(i))
            .map(|s| u32::from(s.count))
            .sum()
    }

    #[test]
    fn the_starter_kit_holds_every_world_block_in_the_hotbar() {
        let inventory = Inventory::starter();
        let ids: Vec<_> = (0..4)
            .map(|i| inventory.slot(i).unwrap().item.block_id())
            .collect();
        assert_eq!(ids, [1, 2, 3, 4]);
        assert_eq!(inventory.held().unwrap().item, Item::Block(1));
        assert!((4..SLOTS).all(|i| inventory.slot(i).is_none()));
    }

    #[test]
    fn selection_stays_on_the_hotbar_and_wraps_when_scrolled() {
        let mut inventory = Inventory::starter();
        inventory.select(8);
        assert_eq!(inventory.selected(), 8);
        inventory.select(9);
        assert_eq!(inventory.selected(), 8, "grid slots cannot be held");
        inventory.scroll(1);
        assert_eq!(inventory.selected(), 0);
        inventory.scroll(-1);
        assert_eq!(inventory.selected(), 8);
        assert_eq!(inventory.held(), None);
    }

    #[test]
    fn tap_then_tap_moves_a_stack_into_an_empty_slot() {
        let mut inventory = Inventory::starter();
        inventory.tap(0);
        assert_eq!(inventory.picked(), Some(0));
        inventory.tap(20);
        assert_eq!(inventory.picked(), None);
        assert_eq!(inventory.slot(0), None);
        assert_eq!(inventory.slot(20).unwrap().item, Item::Block(1));
        assert_eq!(total(&inventory), 4 * 64);
    }

    #[test]
    fn tapping_a_different_item_swaps_and_tapping_the_same_slot_puts_it_back() {
        let mut inventory = Inventory::starter();
        inventory.tap(0);
        inventory.tap(1);
        assert_eq!(inventory.slot(0).unwrap().item, Item::Block(2));
        assert_eq!(inventory.slot(1).unwrap().item, Item::Block(1));
        inventory.tap(2);
        inventory.tap(2);
        assert_eq!(inventory.slot(2).unwrap().item, Item::Block(3));
        assert_eq!(inventory.picked(), None);
    }

    #[test]
    fn same_items_merge_up_to_a_full_stack_and_keep_the_rest() {
        let mut inventory = Inventory::default();
        inventory.set_slot(0, Some(ItemStack::new(Item::Block(1), 40)));
        inventory.set_slot(1, Some(ItemStack::new(Item::Block(1), 50)));
        inventory.tap(0);
        inventory.tap(1);
        assert_eq!(inventory.slot(1).unwrap().count, 64);
        assert_eq!(inventory.slot(0).unwrap().count, 26);
        assert_eq!(total(&inventory), 90);
    }

    #[test]
    fn empty_slots_cannot_be_picked_and_bad_indices_are_ignored() {
        let mut inventory = Inventory::starter();
        inventory.tap(30);
        assert_eq!(inventory.picked(), None);
        inventory.tap(SLOTS);
        inventory.tap(0);
        inventory.cancel_pick();
        assert_eq!(inventory, Inventory::starter());
    }

    #[test]
    fn the_hand_follows_moves_into_the_selected_slot() {
        let mut inventory = Inventory::starter();
        inventory.select(5);
        assert_eq!(inventory.held(), None);
        inventory.tap(2);
        inventory.tap(5);
        assert_eq!(inventory.held().unwrap().item, Item::Block(3));
    }
}
